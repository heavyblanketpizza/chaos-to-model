import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from docling.datamodel.base_models import ConversionStatus
from docling_core.types.doc.document import DoclingDocument

from chaos_to_model.adapters import docling
from chaos_to_model.adapters.docling import (
    DoclingAdapter,
    _cut_short,  # pyright: ignore[reportPrivateUsage]
    _CutShort,  # pyright: ignore[reportPrivateUsage]
)
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ParseConfig

ODS = "docling.backend.opendocument_backend"
BUDGET = (
    "Sheet %s repeats more cells than the limit of %s repeated cells (max_repeated_cells). "
    "%s repeated cells were not converted."
)


def test_doclings_ods_repeat_budget_is_kept_as_the_reason_a_parse_was_cut_short() -> None:
    with _cut_short() as cut:
        logging.getLogger(ODS).warning(BUDGET, "Padding", 100000, 100000)
        logging.getLogger(ODS).warning("Could not read embedded OpenDocument object %s: %s", "x", "y")
        logging.getLogger("docling.backend.msword_backend").warning("repeated cells were not converted")
    logging.getLogger(ODS).warning(BUDGET, "Later", 100000, 1)
    assert cut == [BUDGET % ("Padding", 100000, 100000)]


def test_doclings_latex_fallbacks_are_kept_as_reasons_too() -> None:
    with _cut_short() as cut:
        logging.getLogger("docling.backend.latex.backend").warning(
            "LaTeX parsing failed: %s. Using fallback text extraction.", "bad input"
        )
        logging.getLogger("docling.backend.latex.backend").warning(
            "LaTeX parsing timed out after %ss for '%s'. Returning partial document with raw text fallback.",
            30,
            "a.tex",
        )
    assert len(cut) == 2


def test_a_malformed_warning_from_a_watched_logger_is_not_raised_into_the_conversion() -> None:
    record = logging.LogRecord(ODS, logging.WARNING, __file__, 1, "Sheet %s repeats %s cells", ("one",), None)
    handler = _CutShort()
    handler.emit(record)
    assert handler.messages == []


def test_a_cut_off_that_mentions_a_timeout_is_still_a_partial_parse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def converted(*_: object) -> tuple[object, float]:
        logging.getLogger(ODS).warning(BUDGET, "Timeout log", 100000, 5)
        result = SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            errors=[],
            document=DoclingDocument(name="sheet"),
            confidence=SimpleNamespace(pages={}),
        )
        return result, 0.1

    monkeypatch.setattr(docling, "_run", converted)
    conversion = DoclingAdapter(ParseConfig()).convert(
        tmp_path / "sheet.ods", MediaType.ODS, page_range=None, full_page_ocr=False
    )
    assert conversion.status == "partial_success"
    assert conversion.errors == (f"cut short: {BUDGET % ('Timeout log', 100000, 5)}",)
