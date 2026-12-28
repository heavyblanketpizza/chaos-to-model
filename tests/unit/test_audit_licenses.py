import sys
from email.message import Message

import pytest
from scripts.audit_licenses import (
    Package,
    audit,
    installed_extras,
    license_of,
    load_exceptions,
    runtime_closure,
)


def dist(
    name: str,
    *,
    expression: str | None = None,
    license_text: str | None = None,
    classifiers: tuple[str, ...] = (),
) -> Package:
    metadata = Message()
    metadata["Name"] = name
    if expression:
        metadata["License-Expression"] = expression
    if license_text:
        metadata["License"] = license_text
    for classifier in classifiers:
        metadata["Classifier"] = classifier
    return Package(metadata)


@pytest.mark.parametrize(
    ("distribution", "flagged"),
    [
        (dist("ok", expression="MIT"), False),
        (dist("ok", expression="Apache-2.0 AND BSD-3-Clause"), False),
        (dist("weak", expression="MPL-2.0 AND MIT"), False),
        (dist("gpl", expression="GPL-3.0-only"), True),
        (dist("agpl", expression="AGPL-3.0-or-later"), True),
        (dist("lgpl", license_text="LGPL-2.1"), True),
        (dist("dual", expression="MIT OR GPL-3.0-or-later"), False),
        (dist("both", expression="MIT AND GPL-2.0-only"), True),
        (dist("nested", expression="(MIT OR GPL-2.0) AND LGPL-2.1"), True),
        (dist("bare", license_text="GPLv3"), True),
        (
            dist(
                "classified",
                classifiers=("License :: OSI Approved :: GNU General Public License v3 (GPLv3)",),
            ),
            True,
        ),
        (dist("classified-ok", classifiers=("License :: OSI Approved :: BSD License",)), False),
        (dist("mystery"), True),
    ],
)
def test_policy(distribution: Package, flagged: bool) -> None:
    assert bool(audit([distribution], {})) is flagged


def test_gpl_flagged_with_its_license() -> None:
    [violation] = audit([dist("readline-ish", expression="GPL-3.0-only")], {})
    assert (violation.package, violation.license) == ("readline-ish", "GPL-3.0-only")


def test_exception_honoured() -> None:
    exceptions = {"chardet": "dynamic import only; reviewed 2026-10"}
    assert audit([dist("chardet", license_text="LGPL-2.1")], exceptions) == []


def test_license_of_prefers_the_expression() -> None:
    assert license_of(dist("x", expression="MIT", license_text="see LICENSE")) == "MIT"


def test_runtime_closure_of_this_project_has_no_violations() -> None:
    extras = installed_extras("chaos-to-model")
    closure = runtime_closure("chaos-to-model", extras=extras)
    names = {distribution.metadata["Name"].lower() for distribution in closure}
    assert {"docling", "pylance", "duckdb", "torch"} <= names
    if sys.platform == "darwin":
        assert "ocrmac" in names, "extras requested by different parents are all followed"
    else:
        assert {"onnxruntime", "onnxruntime-gpu"} & names
    assert "pytest" not in names, "dev dependencies are not part of the runtime closure"
    exceptions = load_exceptions(extras=extras)
    assert audit(closure, exceptions) == []
    expected_present = set(exceptions) - ({"cuda-toolkit"} if "cpu" in extras else set())
    assert expected_present <= names, "a reviewed exception names a package the closure no longer has"


def test_runtime_closure_audits_installed_spans_extra_and_scopes_easydict_exception() -> None:
    base_closure = runtime_closure("chaos-to-model", extras=())
    full_closure = runtime_closure("chaos-to-model")
    base_names = {distribution.metadata["Name"].lower().replace("_", "-") for distribution in base_closure}
    full_names = {distribution.metadata["Name"].lower().replace("_", "-") for distribution in full_closure}
    assert "spans" in installed_extras("chaos-to-model")
    assert len(full_closure) > len(base_closure)
    assert {"lettucedetect", "rag-fact-checker", "easydict"} <= full_names
    assert "easydict" not in base_names

    base_exceptions = load_exceptions(extras=())
    assert "easydict" not in base_exceptions
    flagged = {violation.package.lower() for violation in audit(full_closure, base_exceptions)}
    assert "easydict" in flagged

    spans_exceptions = load_exceptions(extras={"spans"})
    assert "easydict" in spans_exceptions
    assert audit(full_closure, spans_exceptions) == []
