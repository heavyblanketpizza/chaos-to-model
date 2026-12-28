import json
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from pathlib import Path
from typing import TypedDict, Unpack

import pytest
from scripts import audit_advisories
from scripts.audit_advisories import (
    EXCEPTIONS,
    LOCKS,
    NO_FIX,
    ROOT,
    Advisory,
    AdvisoryException,
    ExceptionProblem,
    Pin,
    Record,
    Span,
    advisories,
    apply_exceptions,
    audit,
    clear_from,
    fetch_osv,
    listed,
    load_exceptions,
    locked,
    main,
    read_inventory,
)

_LOCK = """
version = 1
revision = 3
requires-python = ">=3.13"

[[package]]
name = "c2m-sidecar"
version = "0.1.0"
source = { virtual = "." }

[[package]]
name = "Pillow"
version = "12.3.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "typing_extensions"
version = "4.16.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "searxng"
version = "2026.10.7+6671d89be"
source = { git = "https://github.com/searxng/searxng?rev=6671d89#6671d89" }
"""
_EMPTY_LOCK = 'version = 1\nrequires-python = ">=3.13"\n'


class FakeOsv:
    def __init__(
        self,
        vulns: Mapping[tuple[str, str], Sequence[str]],
        records: Mapping[str, Mapping[str, object]],
        page: int = 1000,
    ) -> None:
        self.vulns = vulns
        self.records = records
        self.page = page
        self.paths: list[str] = []

    def __call__(self, path: str, body: bytes | None) -> bytes:
        self.paths.append(path)
        if body is None:
            return json.dumps(self.records[path.removeprefix("/v1/vulns/")]).encode()
        assert path == "/v1/querybatch"
        results: list[dict[str, object]] = []
        for query in json.loads(body)["queries"]:
            assert query["package"]["ecosystem"] == "PyPI"
            found = self.vulns.get((query["package"]["name"], query["version"]), ())
            start = int(query.get("page_token", "0"))
            result: dict[str, object] = {}
            if found[start : start + self.page]:
                result["vulns"] = [{"id": identifier} for identifier in found[start : start + self.page]]
            if start + self.page < len(found):
                result["next_page_token"] = str(start + self.page)
            results.append(result)
        return json.dumps({"results": results}).encode()


def osv_record(  # noqa: PLR0913
    identifier: str,
    *,
    package: str = "pillow",
    aliases: Sequence[str] = (),
    severity: str | None = None,
    fixed: Sequence[str] = (),
    summary: str = "",
    span: str = "ECOSYSTEM",
    withdrawn: str | None = None,
    events: Sequence[Mapping[str, str]] | None = None,
    versions: Sequence[str] = (),
) -> dict[str, object]:
    if events is None:
        events = [{"introduced": "0"}, *({"fixed": version} for version in fixed)]
    return {
        "id": identifier,
        "aliases": list(aliases),
        "summary": summary,
        "withdrawn": withdrawn,
        "database_specific": {"severity": severity} if severity else None,
        "affected": [
            {
                "package": {"name": package, "ecosystem": "PyPI"},
                "ranges": [{"type": span, "events": list(events)}],
                "versions": list(versions),
            }
        ],
    }


class _OsvFields(TypedDict, total=False):
    package: str
    aliases: Sequence[str]
    severity: str | None
    fixed: Sequence[str]
    summary: str
    span: str
    withdrawn: str | None
    events: Sequence[Mapping[str, str]] | None
    versions: Sequence[str]


def record(identifier: str, **fields: Unpack[_OsvFields]) -> Record:
    return Record.model_validate(osv_record(identifier, **fields))


def advisory(severity: str, *spans: Span) -> Advisory:
    fixed = tuple(fix for _, fix, _ in spans if fix is not None)
    return Advisory(ids=("X",), severity=severity, fixed=fixed, summary="", spans=spans)


def repository(root: Path, main_lock: str = _LOCK, exceptions: str | None = None) -> Path:
    for relative in LOCKS.values():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(_EMPTY_LOCK)
    (root / LOCKS["main"]).write_text(main_lock)
    if exceptions is not None:
        path = root / EXCEPTIONS
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(exceptions)
    return root


def test_a_lock_gives_its_registry_packages_and_names_the_ones_it_cannot_check(tmp_path: Path) -> None:
    path = tmp_path / "uv.lock"
    path.write_text(_LOCK)
    checked, unchecked = locked(path)
    assert checked == [Pin("pillow", "12.3.0"), Pin("typing-extensions", "4.16.0")]
    assert unchecked == [Pin("searxng", "2026.10.7+6671d89be")]


def test_the_inventory_names_every_source_of_a_version(tmp_path: Path) -> None:
    root = repository(tmp_path)
    (root / LOCKS["sidecar-mlx"]).write_text(_LOCK)
    inventory = read_inventory(root)
    assert inventory.pins == {
        Pin("pillow", "12.3.0"): ("main", "sidecar-mlx"),
        Pin("typing-extensions", "4.16.0"): ("main", "sidecar-mlx"),
    }
    assert inventory.unchecked == {Pin("searxng", "2026.10.7+6671d89be"): ("main", "sidecar-mlx")}


def test_this_repository_is_read_from_all_five_locks() -> None:
    inventory = read_inventory(ROOT)
    sources = {source for named in inventory.pins.values() for source in named}
    assert sources == set(LOCKS)
    assert len(inventory.pins) >= 350
    assert any(pin.name == "pillow" and "main" in named for pin, named in inventory.pins.items())
    assert [pin.name for pin in inventory.unchecked] == ["searxng"]


def test_records_of_one_vulnerability_count_once_at_their_highest_severity() -> None:
    found = advisories(
        Pin("pillow", "12.3.0"),
        [
            record("PYSEC-2026-7", aliases=["CVE-2026-1"], fixed=["13.0.0"]),
            record(
                "GHSA-aaaa", aliases=["CVE-2026-1"], severity="HIGH", fixed=["13.0.0"], summary="Overflow"
            ),
            record("GHSA-bbbb", aliases=["PYSEC-2026-7"], severity="CRITICAL"),
            record("GHSA-cccc", severity="LOW", fixed=["12.3.1"], summary="Another"),
        ],
    )
    assert found == (
        Advisory(
            ids=("CVE-2026-1", "GHSA-aaaa", "GHSA-bbbb", "PYSEC-2026-7"),
            severity="CRITICAL",
            fixed=("13.0.0",),
            summary="Overflow",
            spans=(("0", "13.0.0", None),),
        ),
        Advisory(
            ids=("GHSA-cccc",),
            severity="LOW",
            fixed=("12.3.1",),
            summary="Another",
            spans=(("0", "12.3.1", None),),
        ),
    )


def test_a_record_with_no_label_is_unrated_and_only_this_packages_releases_are_fixes() -> None:
    [found] = advisories(
        Pin("pillow", "12.3.0"),
        [
            record("PYSEC-2026-1", fixed=["4.0", "13.0.0", "not-a-version"]),
            record("PYSEC-2026-2", aliases=["PYSEC-2026-1"], package="other", fixed=["99.0"]),
            record("PYSEC-2026-3", aliases=["PYSEC-2026-1"], span="GIT", fixed=["0123abcd"]),
        ],
    )
    assert (found.severity, found.fixed) == ("UNRATED", ("4.0", "13.0.0", "not-a-version"))


@pytest.mark.parametrize(
    ("version", "found", "expected"),
    [
        (
            "6.19.0",
            [
                advisory("HIGH", ("0", "6.20.0", None)),
                advisory("LOW", ("0", "6.21.4", None)),
                advisory("LOW", ("0", "6.21.1", None)),
            ],
            "6.21.4",
        ),
        ("2.8.0", [advisory("HIGH", ("0", "1.17.1", None), ("2.0", "2.9.0", None))], "2.9.0"),
        ("1.16.0", [advisory("HIGH", ("0", "1.17.1", None), ("2.0", "2.9.0", None))], "1.17.1"),
        (
            "4.2.10",
            [
                advisory("HIGH", ("0", "4.2.20", None), ("5.0", "5.0.14", None), ("5.1", "5.1.8", None)),
                advisory("LOW", ("0", "5.0.3", None)),
            ],
            "5.0.14",
        ),
        ("1.0.0", [advisory("HIGH", ("0", None, "2.0.0")), advisory("LOW", ("0", "2.1.0", None))], "2.1.0"),
        ("1.0.0", [advisory("HIGH", ("0", None, "2.5.0")), advisory("LOW", ("0", "2.1.0", None))], NO_FIX),
        ("12.3.0", [advisory("HIGH", ("0", "13.0.0", None)), advisory("LOW", ("0", None, None))], NO_FIX),
        ("12.3.0", [advisory("HIGH", ("0", "12.0.0", None))], NO_FIX),
        ("1.0", [advisory("HIGH"), advisory("LOW", ("0", "1.2", None))], NO_FIX),
        ("12.3.0", [], ""),
    ],
)
def test_clear_from_is_the_first_release_past_every_advisory(
    version: str, found: list[Advisory], expected: str
) -> None:
    assert clear_from(Pin("package", version), found) == expected


def test_a_long_list_of_advisories_is_read_page_by_page() -> None:
    pin = Pin("pillow", "12.3.0")
    osv = FakeOsv({("pillow", "12.3.0"): ["A", "B", "C"]}, {}, page=1)
    assert listed([pin, Pin("certifi", "2026.11.20")], osv) == {
        pin: ["A", "B", "C"],
        Pin("certifi", "2026.11.20"): [],
    }
    assert osv.paths == ["/v1/querybatch"] * 3


def test_findings_come_worst_first_and_leave_withdrawn_records_out() -> None:
    osv = FakeOsv(
        {
            ("pypdf", "6.19.0"): ["GHSA-high", "GHSA-gone"],
            ("pillow", "12.3.0"): ["GHSA-crit"],
            ("fsspec", "2026.2.0"): ["GHSA-gone"],
        },
        {
            "GHSA-high": osv_record("GHSA-high", package="pypdf", severity="HIGH", fixed=["6.21.4"]),
            "GHSA-crit": osv_record("GHSA-crit", severity="CRITICAL", fixed=["13.0.0"]),
            "GHSA-gone": osv_record("GHSA-gone", severity="CRITICAL", withdrawn="2026-11-01T00:00:00Z"),
        },
    )
    pins = {
        Pin("fsspec", "2026.2.0"): ("sidecar-vllm",),
        Pin("pillow", "12.3.0"): ("main", "sidecar-mlx"),
        Pin("pypdf", "6.19.0"): ("main",),
        Pin("certifi", "2026.11.20"): ("main",),
    }
    findings = audit(pins, osv)
    assert [(finding.pin.name, finding.sources) for finding in findings] == [
        ("pillow", ("main", "sidecar-mlx")),
        ("pypdf", ("main",)),
    ]
    assert [advisory.ids for advisory in findings[1].advisories] == [("GHSA-high",)]


def test_the_report_counts_by_severity_and_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    osv = FakeOsv(
        {("pillow", "12.3.0"): ["GHSA-crit", "GHSA-high"]},
        {
            "GHSA-crit": osv_record(
                "GHSA-crit", severity="CRITICAL", fixed=["13.0.0"], summary="Heap overflow"
            ),
            "GHSA-high": osv_record("GHSA-high", severity="HIGH", fixed=["12.3.1"], aliases=["CVE-2026-2"]),
        },
    )
    assert main(["--details"], fetch=osv, root=repository(tmp_path)) == 1
    assert capsys.readouterr().out.splitlines() == [
        "2 package versions from 1 sources checked against OSV: 1 with advisories, 2 advisories",
        "",
        "package  version  critical  high  moderate  low  unrated  clear from  where",
        "pillow   12.3.0   1         1     0         0    0        13.0.0      main",
        "    critical  GHSA-crit  fixed in 13.0.0  Heap overflow",
        "    high      CVE-2026-2 GHSA-high  fixed in 12.3.1",
        "",
        "not checked, no registry source: searxng 2026.10.7+6671d89be (main)",
    ]


def test_no_advisory_exits_0_and_an_unreachable_database_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = repository(tmp_path)
    assert main([], fetch=FakeOsv({}, {}), root=root) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith("0 with advisories, 0 advisories")

    def unreachable(path: str, body: bytes | None) -> bytes:
        raise OSError(f"no route to {path} for {body is None}")

    assert main([], fetch=unreachable, root=root) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("advisory lookup failed: no route to /v1/querybatch")


def test_spans_come_from_each_line_of_fixes_and_a_record_without_a_fix_is_ignored_when_another_has_one() -> (
    None
):
    [found] = advisories(
        Pin("django", "4.2.10"),
        [
            record(
                "GHSA-line",
                package="django",
                events=[
                    {"introduced": "0"},
                    {"fixed": "4.2.20"},
                    {"introduced": "5.0"},
                    {"fixed": "5.0.14"},
                    {"introduced": "5.1"},
                    {"last_affected": "5.1.7"},
                ],
            ),
            record("PYSEC-open", package="django", aliases=["GHSA-line"], events=[{"introduced": "0"}]),
        ],
    )
    assert found.spans == (("0", "4.2.20", None), ("5.0", "5.0.14", None), ("5.1", None, "5.1.7"))
    assert clear_from(Pin("django", "4.2.10"), [found]) == "4.2.20"


def test_a_release_named_in_an_advisorys_version_list_is_not_clear() -> None:
    [found] = advisories(
        Pin("pkg", "1.0"),
        [
            record(
                "GHSA-list", package="pkg", events=[{"introduced": "0"}, {"fixed": "1.1"}], versions=["1.1"]
            )
        ],
    )
    assert clear_from(Pin("pkg", "1.0"), [found]) == NO_FIX


def test_events_listed_out_of_order_are_paired_in_version_order() -> None:
    [found] = advisories(
        Pin("django", "4.2.10"),
        [
            record(
                "GHSA-shuffled",
                package="django",
                events=[{"introduced": "0"}, {"introduced": "5.0"}, {"fixed": "4.2.20"}, {"fixed": "5.0.14"}],
            )
        ],
    )
    assert found.spans == (("0", "4.2.20", None), ("5.0", "5.0.14", None))


def test_pinned_exceptions_waive_unfixed_advisories_by_alias_and_exit_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exceptions = """
[[exceptions]]
package = "Pillow"
version = "12.3.0"
advisory_ids = ["CVE-2026-1001", "PYSEC-2026-1002"]
reason = "No upstream PyPI release fixes these yet. Reviewed 2026-12-20."
"""
    osv = FakeOsv(
        {("pillow", "12.3.0"): ["PYSEC-2026-1001", "PYSEC-2026-1002"]},
        {
            "PYSEC-2026-1001": osv_record(
                "PYSEC-2026-1001",
                aliases=["CVE-2026-1001", "GHSA-aaaa-1111"],
                summary="Unfixed bug one",
            ),
            "PYSEC-2026-1002": osv_record(
                "PYSEC-2026-1002",
                events=[
                    {"introduced": "10.0.0"},
                    {"fixed": "10.1.0"},
                    {"introduced": "12.0.0"},
                    {"last_affected": "12.3.0"},
                ],
                summary="Older branch fixed, 12.x unfixed",
            ),
        },
    )
    assert main(["--details"], fetch=osv, root=repository(tmp_path, exceptions=exceptions)) == 0
    assert capsys.readouterr().out.splitlines() == [
        "2 package versions from 1 sources checked against OSV: 0 with advisories, 0 advisories (2 excepted)",
        "",
        (
            "excepted: pillow 12.3.0 (main) [CVE-2026-1001, PYSEC-2026-1002]:"
            " No upstream PyPI release fixes these yet. Reviewed 2026-12-20."
        ),
        "    unrated   CVE-2026-1001 GHSA-aaaa-1111 PYSEC-2026-1001  no fix listed  Unfixed bug one",
        "    unrated   PYSEC-2026-1002  fixed in 10.1.0  Older branch fixed, 12.x unfixed",
        "",
        "not checked, no registry source: searxng 2026.10.7+6671d89be (main)",
    ]


def test_unused_or_version_mismatched_exceptions_fail_with_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exceptions = """
[[exceptions]]
package = "pillow"
version = "12.2.0"
advisory_ids = ["CVE-2026-1001"]
reason = "Stale version after upgrade."

[[exceptions]]
package = "pillow"
version = "12.3.0"
advisory_ids = ["CVE-2026-2001", "CVE-2026-2002"]
reason = "Second advisory was withdrawn."
"""
    osv = FakeOsv(
        {("pillow", "12.3.0"): ["PYSEC-2026-2001"]},
        {"PYSEC-2026-2001": osv_record("PYSEC-2026-2001", aliases=["CVE-2026-2001"])},
    )
    assert main([], fetch=osv, root=repository(tmp_path, exceptions=exceptions)) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("0 with advisories, 0 advisories (1 excepted)")
    assert "excepted: pillow 12.3.0 (main) [CVE-2026-2001]: Second advisory was withdrawn." in lines
    assert "exception problem: pillow 12.2.0 (CVE-2026-1001): unused exception" in lines
    assert "exception problem: pillow 12.3.0 (CVE-2026-2002): unused exception" in lines


def test_newly_fixed_excepted_advisory_fails_and_stays_in_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exceptions = """
[[exceptions]]
package = "pillow"
version = "12.3.0"
advisory_ids = ["CVE-2026-3001", "CVE-2026-3002"]
reason = "Waiting for upstream fix."
"""
    osv = FakeOsv(
        {("pillow", "12.3.0"): ["PYSEC-2026-3001", "PYSEC-2026-3002"]},
        {
            "PYSEC-2026-3001": osv_record(
                "PYSEC-2026-3001", aliases=["CVE-2026-3001"], severity="HIGH", fixed=["12.3.1"]
            ),
            "PYSEC-2026-3002": osv_record("PYSEC-2026-3002", aliases=["CVE-2026-3002"]),
        },
    )
    assert main([], fetch=osv, root=repository(tmp_path, exceptions=exceptions)) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("1 with advisories, 1 advisories (1 excepted)")
    assert any("pillow" in line and "12.3.1" in line for line in lines)
    assert "excepted: pillow 12.3.0 (main) [CVE-2026-3002]: Waiting for upstream fix." in lines
    assert "exception problem: pillow 12.3.0 (CVE-2026-3001): fix listed in OSV (12.3.1)" in lines
    assert not any("unused exception" in line for line in lines)


def test_unlisted_advisory_on_an_excepted_package_still_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exceptions = """
[[exceptions]]
package = "pillow"
version = "12.3.0"
advisory_ids = ["CVE-2026-4001"]
reason = "Only this one was reviewed."
"""
    osv = FakeOsv(
        {("pillow", "12.3.0"): ["PYSEC-2026-4001", "PYSEC-2026-4002"]},
        {
            "PYSEC-2026-4001": osv_record("PYSEC-2026-4001", aliases=["CVE-2026-4001"]),
            "PYSEC-2026-4002": osv_record("PYSEC-2026-4002", aliases=["CVE-2026-4002"], severity="MODERATE"),
        },
    )
    assert main([], fetch=osv, root=repository(tmp_path, exceptions=exceptions)) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("1 with advisories, 1 advisories (1 excepted)")
    assert "excepted: pillow 12.3.0 (main) [CVE-2026-4001]: Only this one was reviewed." in lines
    assert not any("exception problem:" in line for line in lines)


@pytest.mark.parametrize(
    ("bad_toml", "expected"),
    [
        (
            (
                '[[exceptions]]\npackage = "pillow"\nversion = "12.3.0"\n'
                'advisory_ids = ["CVE-1"]\nreason = "   "\n'
            ),
            "non-empty reason",
        ),
        (
            '[[exceptions]]\npackage = "pillow"\nversion = "12.3.0"\nadvisory_ids = []\nreason = "why"\n',
            "at least one advisory_id",
        ),
        (
            (
                '[[exceptions]]\npackage = "pillow"\nversion = "12.3.0"\n'
                'advisory_ids = ["CVE-1", "CVE-1"]\nreason = "dup"\n'
            ),
            "duplicate exception",
        ),
        (
            (
                '[[exceptions]]\npackage = "pillow"\nversion = "12.3.0"\n'
                'advisory_ids = ["CVE-1"]\nreason = "ok"\nextra = true\n'
            ),
            "Extra inputs are not permitted",
        ),
        (
            (
                '[[exceptions]]\npackage = "bad name"\nversion = "12.3.0"\n'
                'advisory_ids = ["CVE-1"]\nreason = "ok"\n'
            ),
            "without whitespace",
        ),
        ("unknown_top = 1\n", "Extra inputs are not permitted"),
    ],
)
def test_invalid_exceptions_file_is_rejected_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_toml: str, expected: str
) -> None:
    root = repository(tmp_path, exceptions=bad_toml)
    with pytest.raises(ValueError, match=expected):
        load_exceptions(root / EXCEPTIONS)
    assert main([], fetch=FakeOsv({}, {}), root=root) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("advisory exceptions invalid:")


def test_apply_exceptions_handles_duplicate_pin_entries_without_double_waiving() -> None:
    osv = FakeOsv(
        {("pillow", "12.3.0"): ["PYSEC-1"]},
        {"PYSEC-1": osv_record("PYSEC-1", aliases=["CVE-1"])},
    )
    findings = audit({Pin("pillow", "12.3.0"): ("main",)}, osv)
    evaluation = apply_exceptions(
        findings,
        [AdvisoryException(Pin("pillow", "12.3.0"), ("PYSEC-1", "CVE-1"), "same vuln via two aliases")],
    )
    assert evaluation.findings == ()
    assert evaluation.problems == ()
    assert len(evaluation.waived) == 1
    assert len(evaluation.waived[0].advisories) == 1

    stale = apply_exceptions(
        [],
        [AdvisoryException(Pin("pillow", "12.3.0"), ("PYSEC-1",), "stale")],
    )
    assert stale.problems == (ExceptionProblem(Pin("pillow", "12.3.0"), ("PYSEC-1",), "unused exception"),)


def test_repository_advisory_exceptions_only_reference_locked_pins() -> None:
    inventory = read_inventory(ROOT)
    exceptions = load_exceptions(ROOT / EXCEPTIONS)
    for entry in exceptions:
        assert entry.pin in inventory.pins


def test_fetch_osv_retries_transient_failures_and_fails_fast_on_client_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(audit_advisories.time, "sleep", sleeps.append)

    transient = iter([OSError("reset"), (HTTPStatus.SERVICE_UNAVAILABLE, b""), (HTTPStatus.OK, b"{}")])

    def fake_request(_path: str, _body: bytes | None) -> tuple[int, bytes]:
        outcome = next(transient)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(audit_advisories, "_request_osv", fake_request)
    assert fetch_osv("/v1/querybatch", b"{}") == b"{}"
    assert sleeps == [1.0, 2.0]

    sleeps.clear()
    calls = 0

    def not_found(_path: str, _body: bytes | None) -> tuple[int, bytes]:
        nonlocal calls
        calls += 1
        return HTTPStatus.NOT_FOUND, b""

    monkeypatch.setattr(audit_advisories, "_request_osv", not_found)
    with pytest.raises(OSError, match="answered 404"):
        fetch_osv("/v1/vulns/missing", None)
    assert calls == 1
    assert sleeps == []
