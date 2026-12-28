import importlib.machinery
import importlib.util
import io
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import pytest
import typer
from click import unstyle
from rich.console import Console
from typer.testing import CliRunner

from chaos_to_model.adapters import accelerators
from chaos_to_model.adapters.signing import public_key_path
from chaos_to_model.cli import render
from chaos_to_model.cli.app import app, parse_creator
from chaos_to_model.config import WorkspaceConfig, load_config
from chaos_to_model.core.digest import digest_of, sha256_file
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.core.metadata import CreatorKind, CreatorRole
from chaos_to_model.core.multimodal import AssetRole
from chaos_to_model.core.proxy import family_warning
from chaos_to_model.pipeline.lock import workspace_lock
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    Annotations,
    AssetRow,
    ContextRow,
    CreatorName,
    HeadRow,
    LedgerRow,
    MetadataDecisionRow,
    QaPairRow,
    make_event,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.workspace import Check, Workspace
from tests import corpus, describing
from tests.curation import Seed, curate, native, seed_workspace
from tests.describing import BOOK, BOOK_RECORD, DOWN, MODEL, calling, copy_library, scripted, searxng
from tests.library import ANTHRACNOSE, trilingual
from tests.making import keyed
from tests.stub_chat import stub_chat
from tests.stub_web import stub_web
from tests.synthesis import configure, grounded, misbehaving, synthesis_library

runner = CliRunner()


@pytest.fixture
def library(tmp_path: Path) -> Path:
    root = tmp_path / "library"
    result = runner.invoke(app, ["init", str(root)])
    assert result.exit_code == 0, result.output
    return root


@pytest.fixture
def inbox(tmp_path: Path) -> Path:
    folder = tmp_path / "Downloads"
    folder.mkdir()
    corpus.born_digital_pdf(folder / "prose.pdf")
    corpus.write(folder / "empty.pdf", b"")
    return folder


@pytest.fixture
def doc(library: Path, inbox: Path) -> str:
    c2m(library, "ingest", str(inbox))
    return sha256_file(inbox / "prose.pdf")


def c2m(library: Path, *args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["--workspace", str(library), *args])
    return result.exit_code, unstyle(result.output)


def flat(output: str) -> str:
    return " ".join(output.replace("│", " ").split())


def test_init_honors_workspace_flag_and_has_cross_family_default_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "fresh-ws"
    result = runner.invoke(app, ["-w", str(target), "init"])
    assert result.exit_code == 0, result.output
    assert (target / "c2m.toml").is_file()
    out = unstyle(result.output)
    assert f"c2m -w {target.resolve()} make" in out
    assert f"c2m -w {target.resolve()} doctor" in out
    cfg = Workspace.open(target).config
    generators = [cfg.generator.model, *(model.model for model in cfg.generator_roles.values())]
    assert family_warning(cfg.proxy.model, generators) is None

    in_cwd = tmp_path / "cwd-ws"
    in_cwd.mkdir()
    monkeypatch.chdir(in_cwd)
    local = runner.invoke(app, ["init"])
    assert local.exit_code == 0, local.output
    local_out = unstyle(local.output)
    assert "`c2m make`" in local_out
    assert "`c2m doctor`" in local_out
    assert "-w " not in local_out

    other = tmp_path / "other-ws"
    conflict = runner.invoke(app, ["-w", str(target), "init", str(other)])
    assert conflict.exit_code == 2
    assert "not both" in unstyle(conflict.output)


def test_a_bare_ingest_reads_the_inbox_init_made(library: Path) -> None:
    corpus.born_digital_pdf(library / "raw" / "prose.pdf")
    code, output = c2m(library, "ingest")
    assert code == 0, output
    code, output = c2m(library, "sql", "select count(*) from current_documents")
    assert "1" in output


def test_init_ingest_status_flow(library: Path, inbox: Path) -> None:
    code, output = c2m(library, "ingest", str(inbox))
    assert code == 0, output
    assert "ingest" in output
    code, output = c2m(library, "status")
    assert code == 0, output
    assert "documents" in output
    assert "empty" in output


def test_init_refuses_existing_workspace(library: Path) -> None:
    result = runner.invoke(app, ["init", str(library)])
    assert result.exit_code == 2
    assert "already" in result.output


def test_run_until_profile(library: Path, inbox: Path) -> None:
    c2m(library, "ingest", str(inbox))
    code, output = c2m(library, "run", "--until", "profile")
    assert code == 0, output
    assert "profile" in output


@pytest.mark.parametrize(
    ("args", "exit_code", "said"),
    [
        (("run", "--only", "nope"), 2, "no stage named 'nope'"),
        (("sql", "select nope from nowhere"), 2, "nowhere"),
        (("review", "list"), 0, "No pages are waiting for review"),
        (("review", "resolve", "not-a-target", "--pick", "base"), 2, "DOC:PAGE"),
        (("maintain",), 0, ""),
    ],
    ids=["run an unknown stage", "sql error", "review an empty list", "resolve a bad target", "maintain"],
)
def test_one_command_on_a_new_workspace(
    library: Path, args: tuple[str, ...], exit_code: int, said: str
) -> None:
    code, output = c2m(library, *args)
    assert (code, said in output) == (exit_code, True), output


def test_locked_workspace_exit_2(library: Path, inbox: Path) -> None:
    with workspace_lock(library.resolve()):
        code, output = c2m(library, "ingest", str(inbox))
    assert code == 2
    assert "locked" in output


def test_bad_config_exit_2(library: Path) -> None:
    (library / "c2m.toml").write_text("[screen]\nsample_rat = 1\n")
    code, output = c2m(library, "status")
    assert code == 2
    assert "sample_rat" in output


def test_missing_workspace_exit_2(tmp_path: Path) -> None:
    code, output = c2m(tmp_path / "nowhere", "status")
    assert code == 2
    assert "not a c2m workspace" in output


def test_rights_set_without_evidence_exit_2_and_takes_a_unique_prefix(library: Path, doc: str) -> None:
    code, output = c2m(library, "rights", "set", doc, "--status", "licensed")
    assert code == 2
    assert "requires evidence" in output
    code, output = c2m(
        library, "rights", "set", doc[:12], "--status", "licensed", "--evidence", "contract:12"
    )
    assert code == 0, output
    assert doc in output


def test_rights_set_records_jurisdiction_and_acquisition_method_and_show_states_them(
    library: Path, doc: str
) -> None:
    code, output = c2m(
        library, "rights", "set", doc, "--status", "unknown", "--jurisdiction", "KR",
        "--acquisition-method", "purchase", "--acquisition", "bookshop",
    )  # fmt: skip
    assert code == 0, output
    code, output = c2m(library, "sql", "select jurisdiction, acquisition_method from current_rights")
    assert "KR" in output
    assert "purchase" in output
    code, output = c2m(library, "show", doc)
    assert code == 0, output
    assert "rights unknown (jurisdiction: KR; acquired: purchase, bookshop; evidence: -)" in flat(output)


def test_rights_set_records_where_a_copy_came_from_its_uses_and_its_destruction(
    library: Path, doc: str
) -> None:
    code, output = c2m(
        library, "rights", "set", doc, "--status", "unknown", "--acquisition-path", "unauthorized",
        "--use-profile", "research", "--destroyed-at", "2026-11-05",
    )  # fmt: skip
    assert code == 0, output
    query = "select acquisition_path, use_profile, timezone('UTC', destroyed_at) from current_rights"
    code, output = c2m(library, "sql", query)
    assert "unauthorized" in output
    assert "research" in output
    assert "2026-11-05" in output
    code, output = c2m(library, "rights", "set", doc, "--status", "unknown", "--acquisition-path", "library")
    assert code == 2


def test_a_malformed_jurisdiction_is_a_usage_error(library: Path, doc: str) -> None:
    code, output = c2m(library, "rights", "set", doc, "--status", "unknown", "--jurisdiction", "Korea")
    assert code == 2
    assert "jurisdiction" in output


def test_purchased_copy_status_names_its_replacement(library: Path, inbox: Path, doc: str) -> None:
    code, output = c2m(library, "rights", "set", doc, "--status", "purchased-copy")
    assert code == 2
    assert "--status unknown --acquisition-method purchase" in flat(output)
    code, output = c2m(library, "ingest", str(inbox), "--rights", "purchased-copy")
    assert code == 2
    assert "--rights unknown --acquisition-method purchase" in flat(output)


def test_ingest_with_rights_flags(library: Path, inbox: Path) -> None:
    code, output = c2m(
        library, "ingest", str(inbox), "--rights", "public-domain", "--evidence", "published 1890"
    )
    assert code == 0, output
    code, output = c2m(library, "sql", "select distinct status from current_rights")
    assert "public-domain" in output


def test_sql_prints_table(library: Path, inbox: Path) -> None:
    c2m(library, "ingest", str(inbox))
    code, output = c2m(
        library, "sql", "select media_type, count(*) as n from current_documents group by 1 order by 1"
    )
    assert code == 0, output
    assert "media_type" in output
    assert "pdf" in output


def test_sql_prints_values_as_text_and_takes_statements_without_rows(library: Path) -> None:
    code, output = c2m(library, "sql", "select 'teh [sic] [/b] word' as t")
    assert (code, "teh [sic] [/b] word" in output) == (0, True), output
    assert c2m(library, "sql", "set threads = 1")[0] == 0


def test_show_document(library: Path, doc: str) -> None:
    code, output = c2m(library, "show", doc)
    assert code == 0, output
    assert "documents" in output
    assert "prose.pdf" in output


def test_doctor_reports_and_fails_when_readers_are_down(library: Path) -> None:
    describing.close_services(library)
    code, output = c2m(library, "doctor")
    assert code == 1
    assert "fail reader paddleocr-vl" in output


def test_doctor_only_warns_when_an_optional_check_is_down(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    optional = Check("describe model (optional)", ok=False, detail="refused", optional=True)

    def doctor(required: bool) -> Callable[[Workspace], list[Check]]:
        return lambda _: [Check("macos", ok=required, detail="Darwin"), optional]

    monkeypatch.setattr(Workspace, "doctor", doctor(required=True))
    code, output = c2m(library, "doctor")
    assert (code, "warn" in output) == (0, True)
    monkeypatch.setattr(Workspace, "doctor", doctor(required=False))
    assert c2m(library, "doctor")[0] == 1


def test_no_sandbox_is_recorded_on_the_run_and_doctor_calls_it_out(library: Path) -> None:
    describing.close_services(library)
    corpus.born_digital_pdf(library / "raw" / "prose.pdf")
    result = runner.invoke(app, ["--workspace", str(library), "--no-sandbox", "run", "--until", "ingest"])
    assert result.exit_code == 0, result.output
    query = "select json_extract_string(config_json, '$.sandbox.enabled') from t_runs"
    recorded = runner.invoke(app, ["--workspace", str(library), "sql", query])
    assert "false" in recorded.output
    doctor = runner.invoke(app, ["--workspace", str(library), "--no-sandbox", "doctor"])
    assert doctor.exit_code == 1
    expected_sandbox = "fail sandbox: disabled" if sys.platform == "darwin" else "warn sandbox: disabled"
    assert expected_sandbox in doctor.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.1.1" in result.output


ESSAY = native(
    ("h1", "On Ink"),
    " ".join(
        f"Ink batch {i} dried in {i % 5 + 1} hours on the press floor near the window." for i in range(60)
    ),
)
NOTE = native(" ".join(f"{i}번째 문장은 잉크와 종이의 역사에 관한 이야기입니다." for i in range(12)))


@pytest.fixture
def curated(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "library"
    assert runner.invoke(app, ["init", str(root)]).exit_code == 0
    config = root / "c2m.toml"
    config.write_text(keyed(config.read_text(), tmp_path / "keys" / "signing-key.pem"))
    names = seed_workspace(root, {"essay": Seed(ESSAY), "note": Seed(NOTE, media_type="markdown")})
    assert curate(root, load_config(root / "c2m.toml")).exit_code == 0
    return root, names


def test_cli_keygen_and_force(curated: tuple[Path, dict[str, str]]) -> None:
    root, _ = curated
    code, output = c2m(root, "keygen")
    assert code == 0, output
    assert "signing-key.pub" in output
    code, output = c2m(root, "keygen")
    assert code == 2
    assert "--force" in output
    assert c2m(root, "keygen", "--force")[0] == 0


def test_cli_export_of_an_unknown_profile_or_of_nothing_admitted_exits_2(
    curated: tuple[Path, dict[str, str]],
) -> None:
    root, _ = curated
    code, output = c2m(root, "export", "nope")
    assert code == 2
    assert "no export profile 'nope'" in output
    c2m(root, "keygen")
    code, output = c2m(root, "export", "public")
    assert code == 2
    assert "selects no rows" in output
    assert "rights:unknown" in output


def test_cli_export_then_verify(curated: tuple[Path, dict[str, str]]) -> None:
    root, names = curated
    c2m(root, "keygen")
    for name in names.values():
        code, output = c2m(
            root, "rights", "set", name, "--status", "public-domain", "--evidence", "published 1850"
        )
        assert code == 0, output
    code, output = c2m(root, "export", "public")
    assert code == 0, output
    assert "signed" in output
    [export] = (root / "exports" / "public").iterdir()
    assert export.name in output
    code, output = c2m(root, "export", "public")
    assert code == 0, output
    assert "unchanged" in output
    code, output = c2m(root, "verify", str(export))
    assert code == 0, output
    assert "verified" in output
    (export / "README.md").write_text("tampered")
    code, output = c2m(root, "verify", str(export))
    assert code == 1
    assert "README.md" in output


def test_cli_sensitivity_set_requires_a_note(curated: tuple[Path, dict[str, str]]) -> None:
    root, names = curated
    code, _ = c2m(root, "sensitivity", "set", names["essay"], "--level", "private")
    assert code == 2
    code, output = c2m(
        root, "sensitivity", "set", names["essay"][:10], "--level", "private", "--note", "a diary"
    )
    assert code == 0, output
    code, output = c2m(
        root, "sql", "select level, decided_by from document_sensitivity where level = 'private'"
    )
    assert "private" in output


def test_cli_status_corpus(curated: tuple[Path, dict[str, str]]) -> None:
    root, _ = curated
    code, output = c2m(root, "status", "--corpus")
    assert code == 0, output
    for heading in ("corpus", "works", "languages", "sensitivity", "quality", "rights"):
        assert heading in output
    assert "ko" in output


@pytest.fixture
def synthesis(tmp_path: Path) -> Path:
    synthesis_library(tmp_path / "synth", WorkspaceConfig())
    return tmp_path / "synth"


def test_synthesize_reports_both_stages(synthesis: Path) -> None:
    with stub_chat(grounded) as stub:
        configure(synthesis, stub)
        code, output = c2m(synthesis, "synthesize", "--limit", "2")
    assert code == 0, output
    assert "contexts" in output
    assert "synthesize" in output


def test_synthesize_without_a_generator_is_a_usage_error(synthesis: Path) -> None:
    (synthesis / "c2m.toml").write_text('[generator]\nbase_url = "http://127.0.0.1:9/v1"\n')
    code, output = c2m(synthesis, "synthesize")
    assert code == 2
    assert "generator is not ready" in output
    assert "fix [generator] in c2m.toml" in output, "an error's square brackets are text, not markup"


def test_status_synthesis_renders_a_table_per_recipe(synthesis: Path) -> None:
    with stub_chat(grounded) as stub:
        configure(synthesis, stub)
        code, output = c2m(synthesis, "status", "--synthesis")
    assert code == 0, output
    for name in ("qa", "rephrase", "entigraph", "passages done", "accepted"):
        assert name in output


def test_status_synthesis_names_the_defaults_phase_5_changed(synthesis: Path) -> None:
    with stub_chat(grounded) as stub:
        (synthesis / "c2m.toml").write_text(
            f'[generator]\nbase_url = "{stub.base_url}"\nmodel = "stub/model"\n'
        )
        code, output = c2m(synthesis, "status", "--synthesis")
    assert code == 0, output
    said = " ".join(output.split())
    assert "rephrase is off by default" in said
    assert "sft_abstain = false" in said
    assert "qa asks 8 questions a passage" in said


def test_status_synthesis_warns_when_outputs_open_alike(synthesis: Path) -> None:
    def opening(reply: dict[str, Any]) -> dict[str, Any]:
        text = str(reply["content"])
        opened = f"In this passage the author explains with great care that {text}"
        return reply if text.startswith("{") else {**reply, "content": opened}

    with stub_chat(misbehaving(opening)) as stub:
        configure(synthesis, stub).synthesize()
        code, output = c2m(synthesis, "status", "--synthesis")
    assert code == 0, output
    said = " ".join(output.split())
    assert "rephrase: 1.00 of its outputs open alike" in said
    assert "above 0.2" in said


def test_synthesize_names_recipes_no_profile_exports(synthesis: Path) -> None:
    with stub_chat(grounded) as stub:
        (synthesis / "c2m.toml").write_text(
            f'[generator]\nbase_url = "{stub.base_url}"\nmodel = "stub/model"\n'
            "[exports.research]\nrecipes = []\n"
        )
        code, output = c2m(synthesis, "synthesize", "--limit", "1")
    assert code == 0, output
    listed = "no export profile lists bridge, dialogue, entigraph, focal, qa, solve, spa"
    assert listed in " ".join(output.split())


@pytest.fixture(scope="module")
def book_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("metadata") / "library"
    return root, describing.seed_library(root)[BOOK]


@pytest.fixture
def books(
    book_template: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, str]:
    template, book = book_template
    root = tmp_path / "books"
    copy_library(template, root)
    describing.configure(root, f"{DOWN}/v1")
    monkeypatch.setattr(render.out, "width", 400)
    return root, book


def describe_book(root: Path, *args: str) -> tuple[int, str]:
    with stub_web({}) as site:
        site.routes["/search"] = searxng(
            (f"{site.base_url}/book", "홍계월전 | 가상출판", "작자 미상 고전소설")
        )
        script = scripted(calling("web_search", {"query": "홍계월전 김가람"}), calling("submit", BOOK_RECORD))
        with stub_chat(script, models=(MODEL,)) as chat:
            describing.configure(root, chat.base_url, site.base_url)
            return c2m(root, "metadata", "describe", *args)


def test_describe_probe_failure_exits_2(books: tuple[Path, str]) -> None:
    root, _ = books
    code, output = c2m(root, "metadata", "describe")
    assert code == 2
    assert "start the model server" in flat(output)
    assert "fix [describe] in c2m.toml" in flat(output), "an error's square brackets are text, not markup"
    with stub_chat(scripted(calling("submit", BOOK_RECORD)), models=(MODEL,)) as chat:
        describing.configure(root, chat.base_url, DOWN)
        code, output = c2m(root, "metadata", "describe")
    assert code == 2
    assert 'sidecar/search.sh, or set search = "off" under [describe.web]' in flat(output)
    assert "run " in flat(output)
    code, output = c2m(root, "metadata", "describe", "--all", "abcdef12")
    assert (code, "not both" in output) == (2, True)


def test_metadata_set_validates_and_writes(books: tuple[Path, str]) -> None:
    person = CreatorKind.PERSON
    assert parse_creator("홍길동") == CreatorName(name="홍길동", kind=person, role=CreatorRole.AUTHOR)
    assert parse_creator(" 김민수 | | editor ") == CreatorName(
        name="김민수", kind=person, role=CreatorRole.EDITOR
    )
    assert parse_creator("문화체육관광부|organization").kind is CreatorKind.ORGANIZATION
    for value, message in (("김민수|robot", "kind 'robot'"), ("김민수|person|boss", "role 'boss'")):
        with pytest.raises(ConfigError, match=message):
            parse_creator(value)
    root, book = books
    code, output = c2m(
        root, "metadata", "set", book[:10], "--creator", "홍길동", "--creator", "김민수|person|translator",
        "--clear", "publisher", "--note", "from the cover",
    )  # fmt: skip
    assert code == 0, output
    assert f"{(root / 'inbox' / BOOK).resolve()} written" in flat(output)
    [decision] = TableStore(root).rows("metadata_decisions", MetadataDecisionRow)
    assert [(creator.name, creator.role) for creator in decision.creators or ()] == [
        ("홍길동", "author"),
        ("김민수", "translator"),
    ]
    assert decision.cleared == ("publisher",)
    code, output = c2m(root, "metadata", "set", book[:10], "--clear", "subtitle", "--note", "n")
    assert code == 2
    code, output = c2m(root, "metadata", "set", book[:10], "--title", "홍계월전")
    assert (code, "--note" in output) == (2, True)


def test_restore_all_cli(books: tuple[Path, str]) -> None:
    root, book = books
    path = (root / "inbox" / BOOK).resolve()
    code, output = describe_book(root)
    assert code == 0, output
    assert f"{path} written" in flat(output)
    assert c2m(root, "metadata", "restore")[0] == 2
    code, output = c2m(root, "metadata", "restore", "--all")
    assert code == 0, output
    assert f"{path} restored" in flat(output)
    assert path.read_bytes() == ObjectStore(root).path_of(book).read_bytes()
    code, output = c2m(root, "metadata", "write")
    assert (code, f"{path} restored-skip" in flat(output)) == (0, True)


def test_status_metadata_and_show(books: tuple[Path, str]) -> None:
    root, book = books
    assert describe_book(root)[0] == 0
    code, output = c2m(root, "status", "--metadata")
    assert code == 0, output
    text = flat(output)
    for expected in (
        "title 0 1 0 0 0",
        "missing in the file 1",
        "still missing 0",
        "descriptions 1",
        "tokens 2 in, 2 out",
        "files 1 written, 0 restored",
    ):
        assert expected in text, expected
    code, output = c2m(root, "show", book[:10])
    assert code == 0, output
    text = flat(output)
    for expected in (
        "metadata described by stub/model@unpinned",
        "title (model): 홍계월전",
        "creators (model): 김가람 (person, author)",
        "publisher (model): 가상출판",
        f"editions {(root / 'inbox' / BOOK).resolve()}: written",
    ):
        assert expected in text, expected


@pytest.fixture(scope="module")
def shelves(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    root = tmp_path_factory.mktemp("shelves") / "library"
    assert runner.invoke(app, ["init", str(root)]).exit_code == 0
    return root, trilingual(root)


def test_search_shows_the_chunk_under_its_document_and_page(shelves: tuple[Path, dict[str, str]]) -> None:
    root, _ = shelves
    code, output = c2m(root, "search", "탄저병이 발생하는 시기")
    assert code == 0, output
    head, first, snippet, *_ = (line for line in output.splitlines() if not line.startswith("Indexing"))
    assert head.startswith("search 탄저병이 발생하는 시기 · cut into runs of 2 and 3 characters")
    assert head.endswith(" of 7 chunks")
    assert first.startswith("  1  사과 재배 길잡이 · page 2 · score ")
    assert ANTHRACNOSE in snippet
    code, shown = c2m(root, "show", first.rsplit(" · ", 1)[1])
    assert code == 0, shown
    assert shown.startswith("chunks"), "the id a search prints is the row `c2m show` takes"


def test_search_cuts_a_query_without_hangul_into_words_and_k_bounds_it(
    shelves: tuple[Path, dict[str, str]],
) -> None:
    root, _ = shelves
    code, output = c2m(root, "search", "Who kept ledgers by the type case?", "-k", "1")
    assert code == 0, output
    head, first, snippet = (line for line in output.splitlines() if not line.startswith("Indexing"))
    assert head.endswith("cut into stemmed words · the best 1 of 7 chunks")
    assert first.startswith("  1  On Presses · page 2 · score ")
    assert "kept a ledger beside the type cases" in snippet
    code, output = c2m(root, "search", "Où les villageois apportaient-ils le blé ?", "-k", "1")
    assert code == 0, output
    assert "  1  Les Moulins de la vallée · page 2 · score " in output


def test_search_says_when_it_indexes_and_plainly_when_nothing_matches(tmp_path: Path) -> None:
    root = tmp_path / "library"
    assert runner.invoke(app, ["init", str(root)]).exit_code == 0
    trilingual(root)
    nothing = "Nothing in the library's 7 chunks matches 'quagga'.\n"
    assert c2m(root, "search", "quagga") == (0, f"Indexing 7 chunks for search.\n{nothing}")
    assert c2m(root, "search", "quagga") == (0, nothing)


def test_search_of_a_new_workspace_and_a_k_of_nothing(library: Path) -> None:
    assert c2m(library, "search", "anything") == (
        0,
        "The library holds no chunks yet, so nothing can match.\n",
    )
    code, output = c2m(library, "search", "anything", "-k", "0")
    assert code == 2
    assert "-k" in output


def test_subcommand_and_subgroup_help_show_signal_deck_mark_on_tty_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("C2M_OPENING", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    for args in (["status", "--help"], ["rights", "--help"], ["rights", "set", "--help"]):
        off_tty = runner.invoke(app, args)
        assert off_tty.exit_code == 0, off_tty.output
        assert "M O D E L" not in off_tty.output

        buf = io.StringIO()
        tty_console = Console(
            file=buf, width=100, height=40, force_terminal=True, soft_wrap=True, emoji=False
        )
        monkeypatch.setattr(render, "out", tty_console)
        on_tty = runner.invoke(app, args)
        assert on_tty.exit_code == 0, on_tty.output
        assert "M O D E L" in unstyle(buf.getvalue()), args

    monkeypatch.setenv("C2M_OPENING", "off")
    buf = io.StringIO()
    monkeypatch.setattr(
        render, "out", Console(file=buf, width=100, height=40, force_terminal=True, soft_wrap=True)
    )
    suppressed = runner.invoke(app, ["status", "--help"])
    assert suppressed.exit_code == 0
    assert "M O D E L" not in unstyle(buf.getvalue())


def test_export_inspect_and_calibrate_exit_130_on_interrupt(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: object, **__: object) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(Workspace, "export", boom)
    code, output = c2m(library, "export", "public")
    assert (code, "aborted" in output) == (130, True), output

    monkeypatch.setattr(Workspace, "inspect_document", boom)
    code, output = c2m(library, "inspect", "abcdef12")
    assert (code, "aborted" in output) == (130, True), output

    monkeypatch.setattr(Workspace, "calibration_queue", boom)
    code, output = c2m(library, "calibrate")
    assert (code, "aborted" in output) == (130, True), output

    fake_pair = make_object(
        QaPairRow,
        producer="0" * 64,
        lineage=Lineage(sources=(), steps=()),
        recipe="qa",
        context_id="ctx-1",
        doc_sha256="a" * 64,
        sample=0,
        facets=(),
        question="Q?",
        answer="A.",
        short_answer="A",
        evidence=(),
        language="en",
        generator_model="stub/model",
        revision="rev",
        prompt_id="p",
        seed=0,
        generation_id="g",
        finish_reason="stop",
        checks=(),
        accepted=True,
    )

    def one_pair(_self: Workspace) -> list[QaPairRow]:
        return [fake_pair]

    def no_assets(_self: Workspace, _pair: QaPairRow) -> tuple[()]:
        return ()

    monkeypatch.setattr(Workspace, "calibration_queue", one_pair)
    monkeypatch.setattr(Workspace, "pair_assets", no_assets)

    for abort_error in (typer.Abort, click.Abort):

        def abort_prompt(*_: object, _err: type[BaseException] = abort_error, **__: object) -> str:
            raise _err

        monkeypatch.setattr(typer, "prompt", abort_prompt)
        code, output = c2m(library, "calibrate")
        assert (code, "aborted" in output) == (130, True), output


def test_inspect_non_paginated_document_skips_sandbox(
    curated: tuple[Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, names = curated

    def no_sandbox(*_: object, **__: object) -> Any:
        raise AssertionError("non-paginated inspect must not launch a sandbox")

    monkeypatch.setattr(Workspace, "_sandbox", no_sandbox)
    code, output = c2m(root, "inspect", names["note"][:12])
    assert code == 0, output
    assert "no pages" in output


def test_doctor_checks_mlx_vlm_embedding_and_proxy_family(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    describing.close_services(library)
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None) -> importlib.machinery.ModuleSpec | None:
        return None if name == "mlx_vlm" else original_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    baseline = {check.name: check for check in Workspace.open(library).doctor()}
    assert baseline["mlx-vlm"].optional
    assert not baseline["mlx-vlm"].ok
    assert "proxy student family" not in baseline
    assert "decontamination embedding" not in baseline

    cfg = Workspace.open(library).config
    config_path = library / "c2m.toml"
    text = config_path.read_text(encoding="utf-8")
    head, marker, tail = text.partition("[decontamination.embedding]")
    assert marker
    updated = (
        head.replace(
            f'model = "{cfg.proxy.model}"',
            f'model = "{cfg.generator.model}"',
            1,
        )
        + marker
        + tail.replace("enabled = false", "enabled = true", 1)
        + '\n[exports.vlm]\ntrainer = "mlx-vlm"\n'
    )
    config_path.write_text(updated, encoding="utf-8")
    checks = {check.name: check for check in Workspace.open(library).doctor()}
    assert not checks["mlx-vlm"].optional
    assert not checks["mlx-vlm"].ok
    assert not checks["decontamination embedding"].optional
    assert not checks["decontamination embedding"].ok
    assert checks["proxy student family"].optional
    assert not checks["proxy student family"].ok


def test_show_summarizes_large_svg_and_html_and_status_corpus_report_assets(
    curated: tuple[Path, dict[str, str]],
) -> None:
    root, names = curated
    doc = names["essay"]
    tables = TableStore(root)
    producer = digest_of({"seed": "assets", "doc": doc})
    lineage = Lineage(sources=(), steps=())
    chart_bytes = b"chart-bytes"
    fig_bytes = b"figure-bytes"
    objects = ObjectStore(root)
    chart_sha = objects.put_bytes(chart_bytes)
    fig_sha = objects.put_bytes(fig_bytes)
    svg_blob = "<svg>" + "x" * 300 + "</svg>"
    html_blob = "<table>" + "y" * 250 + "</table>"
    chart_row = make_object(
        AssetRow,
        producer=producer,
        lineage=lineage,
        doc_sha256=doc,
        parse_id=None,
        anchor="chart-1",
        role=AssetRole.CHART,
        asset_sha256=chart_sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=200,
        height=100,
        byte_size=len(chart_bytes),
        page_no=1,
        raw_bbox=None,
        crop_bbox=None,
        page_width_pt=None,
        page_height_pt=None,
        render_dpi=200,
        caption_text="Revenue chart",
        citing_element_refs=(),
        structured_html=html_blob,
        structured_latex=None,
        structured_table_md=None,
        svg_source=svg_blob,
        phash64="0" * 16,
        entropy=3.0,
        blur_variance=100.0,
        aspect_ratio=2.0,
        c2pa_mining_policy="notAllowed",
        effective_rights="notAllowed",
    )
    fig_row = chart_row.model_copy(
        update={
            "id": digest_of({"fig": fig_sha}),
            "anchor": "fig-1",
            "role": AssetRole.FIGURE,
            "asset_sha256": fig_sha,
            "byte_size": len(fig_bytes),
            "caption_text": "Press diagram",
            "structured_html": None,
            "svg_source": None,
            "c2pa_mining_policy": "allowed",
            "effective_rights": "allowed",
        }
    )
    tables.insert_if_absent("assets", [chart_row, fig_row])
    tables.upsert_heads(
        [HeadRow(entity="asset", key=doc, producer=producer, run_id="seed", updated_at=utcnow())]
    )

    code, shown = c2m(root, "show", chart_row.id)
    assert code == 0, shown
    assert f"<{len(svg_blob):,} chars>" in shown
    assert f"<{len(html_blob):,} chars>" in shown
    assert "x" * 100 not in shown

    workspace = Workspace.open(root)
    snapshot = workspace.status()
    assert snapshot.assets == {"chart": 1, "figure": 1}
    assert snapshot.opted_out_assets == 1
    corpus_report = workspace.corpus()
    assert corpus_report.assets == {"chart": 1, "figure": 1}
    assert corpus_report.opted_out_assets == 1

    code, output = c2m(root, "status", "--corpus")
    assert code == 0, output
    assert "2 (chart 1, figure 1, 1 opted out)" in output
    assert "assets (extracted)" in output


def test_vet_probes_deep_generator_when_vision_checks_and_deep_role_configured(synthesis: Path) -> None:
    with stub_chat(grounded) as stub:
        assert configure(synthesis, stub).synthesize(limit=2).exit_code == 0
        (synthesis / "c2m.toml").write_text(
            f'[generator]\nbase_url = "{stub.base_url}"\nmodel = "stub/model"\n'
            '[generators.deep]\nbase_url = "http://127.0.0.1:9/v1"\nmodel = "stub/deep"\n'
            '[vet]\nchecks = ["difficulty_band"]\n',
            encoding="utf-8",
        )
        code, output = c2m(synthesis, "vet")
    assert code == 2, output
    assert "the deep generator is not ready" in flat(output)
    assert "fix [generators.deep] in c2m.toml" in flat(output)


def test_calibrate_open_displays_and_launches_pair_assets(
    curated: tuple[Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, names = curated
    doc = names["essay"]
    tables = TableStore(root)
    objects = ObjectStore(root)
    asset_sha = objects.put_bytes(b"\x89PNG\r\n\x1a\nfake")
    asset_producer = digest_of({"seed": "calibrate-asset", "doc": doc})
    lineage = Lineage(sources=(), steps=())
    asset_row = make_object(
        AssetRow,
        producer=asset_producer,
        lineage=lineage,
        doc_sha256=doc,
        parse_id=None,
        anchor="fig-cal",
        role=AssetRole.FIGURE,
        asset_sha256=asset_sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=120,
        height=80,
        byte_size=12,
        page_no=1,
        raw_bbox=None,
        crop_bbox=None,
        page_width_pt=None,
        page_height_pt=None,
        render_dpi=150,
        caption_text="Ink press diagram",
        citing_element_refs=(),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0" * 16,
        entropy=2.0,
        blur_variance=50.0,
        aspect_ratio=1.5,
        c2pa_mining_policy="allowed",
        effective_rights="allowed",
    )
    tables.insert_if_absent("assets", [asset_row])
    tables.upsert_heads(
        [HeadRow(entity="asset", key=doc, producer=asset_producer, run_id="seed", updated_at=utcnow())]
    )

    con = Workspace.open(root).sql(
        "select entity, producer from t_heads "
        "where key = ? and entity in ('composition', 'language', 'pii', 'quality')",
        [doc],
    )
    assert con is not None
    heads = dict(con.fetchall())
    ctx_producer = digest_of({"seed": "calibrate-ctx", "doc": doc})
    context_row = make_object(
        ContextRow,
        producer=ctx_producer,
        lineage=lineage,
        doc_sha256=doc,
        profile="research",
        policy="policy-1",
        composition=heads["composition"],
        annotations=Annotations(language=heads["language"], pii=heads["pii"], quality=heads["quality"]),
        context_no=0,
        text="Ink dried near the window.",
        text_sha256=digest_of({"text": "Ink dried near the window."}),
        chars=26,
        language="en",
        block_ids=(),
        block_starts=(),
        pages=(1,),
        redactions=0,
        asset_ids=(asset_sha,),
    )
    tables.insert_if_absent("contexts", [context_row])
    tables.upsert_heads(
        [
            HeadRow(
                entity="contexts",
                key=f"research:{doc}",
                producer=ctx_producer,
                run_id="seed",
                updated_at=utcnow(),
            )
        ]
    )
    pair_producer = digest_of({"seed": "calibrate-pair", "doc": doc})
    pair_row = make_object(
        QaPairRow,
        producer=pair_producer,
        lineage=lineage,
        recipe="interleaved_qa",
        context_id=context_row.id,
        doc_sha256=doc,
        sample=0,
        facets=(),
        question="What does the ink press diagram show?",
        answer="It shows the press floor.",
        short_answer="press floor",
        evidence=(),
        language="en",
        generator_model="stub/model",
        revision="rev",
        prompt_id="prompt",
        seed=0,
        generation_id="gen",
        finish_reason="stop",
        checks=(),
        accepted=True,
    )
    tables.insert_if_absent("qa_pairs", [pair_row])
    tables.upsert_heads(
        [
            HeadRow(
                entity="synthesis",
                key=f"interleaved_qa:{context_row.id}",
                producer=pair_producer,
                run_id="seed",
                updated_at=utcnow(),
            )
        ]
    )

    launched: list[str] = []

    def fake_launch(target: str, *_: object, **__: object) -> int:
        launched.append(target)
        return 0

    monkeypatch.setattr(typer, "launch", fake_launch)
    result = runner.invoke(app, ["--workspace", str(root), "calibrate", "--open"], input="q\n")
    assert result.exit_code == 0, result.output
    out = unstyle(result.output)
    assert "[figure]" in out
    assert asset_sha[:12] in out
    assert "Ink press diagram" in out
    assert launched == [str(objects.path_of(asset_sha))]


def test_review_resolve_escapes_brackets_in_reader_name(
    library: Path, doc: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def noop(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(Workspace, "resolve_review", noop)
    code, output = c2m(library, "review", "resolve", f"{doc[:12]}:1", "--pick", "reader[/v1]")
    assert code == 0, output
    assert "now reads from reader[/v1]." in output


def test_describe_emits_write_progress_during_pdf_write_back(books: tuple[Path, str]) -> None:
    root, _ = books
    events: list[tuple[str, int, int]] = []
    with stub_web({}) as site:
        site.routes["/search"] = searxng(
            (f"{site.base_url}/book", "홍계월전 | 가상출판", "작자 미상 고전소설")
        )
        script = scripted(calling("web_search", {"query": "홍계월전 김가람"}), calling("submit", BOOK_RECORD))
        with stub_chat(script, models=(MODEL,)) as chat:
            describing.configure(root, chat.base_url, site.base_url)
            report = Workspace.open(root).describe(
                on_progress=lambda stage, done, total: events.append((stage, done, total))
            )
    assert report.exit_code == 0
    assert ("write", 0, 1) in events
    assert ("write", 1, 1) in events
    assert events.index(("write", 0, 1)) < events.index(("write", 1, 1))


def test_show_interactive_without_ident_and_flag_validation(library: Path, inbox: Path) -> None:
    code, output = c2m(library, "show")
    assert code == 2
    assert "c2m show -i" in output

    code, output = c2m(library, "show", "--plain", "-i")
    assert code == 2
    assert "not both" in output

    code, output = c2m(library, "show", "-i")
    assert code == 2
    assert "no rows to browse yet" in output

    c2m(library, "ingest", str(inbox / "prose.pdf"))
    doc_sha = sha256_file(inbox / "prose.pdf")
    code, output = c2m(library, "show", "-i", "--still")
    assert code == 0, output
    assert doc_sha[:12] in output or "prose.pdf" in output


def test_cli_help_metavars_and_opening_help() -> None:
    for args in (["ingest", "--help"], ["rights", "set", "--help"]):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, res.output
        out = unstyle(res.output)
        assert "STATUS" in out, args
        assert "PARSE" not in out, args

    opening_res = runner.invoke(app, ["opening", "--help"])
    assert opening_res.exit_code == 0, opening_res.output
    assert "and\nC2M_OPENING=off" not in unstyle(opening_res.output)


def test_doctor_and_status_failures_cli_show_hints_and_details(library: Path) -> None:
    describing.close_services(library)
    code, output = c2m(library, "doctor")
    assert code == 1
    assert "sidecar/serve.sh paddleocr-vl" in output
    expected_gen_hint = (
        "mlx_lm.server --model"
        if sys.platform == "darwin"
        else "uv run python -m scripts.serve_model run --role generator"
    )
    assert expected_gen_hint in output

    tables = TableStore(library)
    tables.insert_if_absent(
        "ledger",
        [
            make_event(
                LedgerRow,
                stage="figures",
                unit_key="doc1:fig1",
                cache_key="ck1",
                run_id="run1",
                status="failed",
                error_code="describer_down",
                error_message="connection refused on 127.0.0.1:8003",
                traceback_sha256=None,
                retryable=True,
                started_at=utcnow(),
                duration_s=0.2,
                pages=None,
                label=None,
                heads=(),
            )
        ],
    )
    code, output = c2m(library, "status", "--failures")
    assert code == 0, output
    assert "detail" in output
    assert "figures:describer_down" in output
    assert "connection refused on 127.0.0.1:8003" in output


def test_standalone_verify_outside_workspace_and_show_interactive_plain_fallbacks(
    library: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = tmp_path / "standalone-key.pem"
    cfg = library / "c2m.toml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace(
            'key = "~/.config/chaos-to-model/signing-key.pem"',
            f'key = "{key}"',
        ),
        encoding="utf-8",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text(
        "Standalone verify export content with enough clean text to export. " * 20,
        encoding="utf-8",
    )
    ws = Workspace.open(library, sandbox=False)
    assert c2m(library, "keygen")[0] == 0
    assert ws.ingest([docs]).exit_code == 0
    assert ws.run().exit_code == 0
    exported = ws.export("quick")

    outside = tmp_path / "not_a_workspace"
    outside.mkdir()
    monkeypatch.chdir(outside)
    res_plain = runner.invoke(
        app,
        ["verify", str(exported.path), "--public-key", str(public_key_path(key)), "--plain"],
    )
    assert res_plain.exit_code == 0, res_plain.output
    assert "verified " in res_plain.output

    doc_sha = ws.first_browse_row_id()
    assert doc_sha is not None
    pipe_buf = io.StringIO()
    pipe_console = Console(file=pipe_buf, width=140, height=40, force_terminal=False)
    monkeypatch.setattr(render, "out", pipe_console)
    res_pipe = runner.invoke(app, ["-w", str(library), "show", "-i"])
    assert res_pipe.exit_code == 0, res_pipe.output
    pipe_out = pipe_buf.getvalue()
    assert doc_sha[:12] in pipe_out
    assert "LIVE DECK" not in pipe_out
    assert "╭─" not in pipe_out

    tty_buf = io.StringIO()
    tty_console = Console(file=tty_buf, width=140, height=40, force_terminal=True)
    monkeypatch.setattr(render, "out", tty_console)
    monkeypatch.setenv("C2M_DECK", "plain")
    res_env = runner.invoke(app, ["-w", str(library), "show", "-i"])
    assert res_env.exit_code == 0, res_env.output
    env_out = tty_buf.getvalue()
    assert doc_sha[:12] in env_out
    assert "LIVE DECK" not in env_out
    assert "╭─" not in env_out


def test_serve_embeddings_help_and_error_before_loading_print(
    library: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    help_res = runner.invoke(app, ["serve-embeddings", "--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "on this Mac" not in unstyle(help_res.output)

    monkeypatch.setattr(accelerators, "mlx_backend", lambda: (False, "no mlx installed"))
    res = runner.invoke(app, ["-w", str(library), "serve-embeddings"])
    assert res.exit_code == 2
    assert "Loading " not in res.output
    assert "needs MLX" in res.output
