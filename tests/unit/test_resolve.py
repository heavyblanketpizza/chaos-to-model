import pytest

from chaos_to_model.adapters.engine import OCR
from chaos_to_model.config import EscalateConfig
from chaos_to_model.stages.escalate import needs_vlm, resolve, vlm_reasons
from chaos_to_model.stages.profile import Route
from chaos_to_model.store.rows import PageSummary

PREFERENCE = ("paddleocr-vl", "glm-ocr", "base")
TEXT = "Scanned page: The quick brown fox. 한국어 문장입니다. 데이터 합성."
OTHER = "Completely different words about another subject entirely."


@pytest.mark.parametrize(
    ("texts", "selected", "method"),
    [
        ({"base": TEXT, "paddleocr-vl": TEXT}, "paddleocr-vl", "agree"),
        ({"base": OTHER, "paddleocr-vl": TEXT, "glm-ocr": TEXT}, "paddleocr-vl", "majority"),
        ({"base": TEXT, "paddleocr-vl": OTHER, "glm-ocr": TEXT}, "glm-ocr", "majority"),
        ({"base": TEXT, "paddleocr-vl": OTHER, "glm-ocr": "zzz qqq xxx www"}, "paddleocr-vl", "review"),
        ({"base": "", "paddleocr-vl": TEXT}, "paddleocr-vl", "review"),
        ({"base": "", "paddleocr-vl": ""}, "paddleocr-vl", "review"),
        ({"base": "   ", "paddleocr-vl": "\n"}, "paddleocr-vl", "review"),
    ],
)
def test_resolve(texts: dict[str, str], selected: str, method: str) -> None:
    resolution = resolve(texts, PREFERENCE, tau=0.9)
    assert (resolution.selected, resolution.method, resolution.needs_review) == (
        selected,
        method,
        method == "review",
    )


def test_resolve_scores_every_pair_in_preference_order() -> None:
    resolution = resolve({"glm-ocr": TEXT, "base": TEXT, "paddleocr-vl": OTHER}, PREFERENCE, tau=0.9)
    pairs = [(score.a, score.b) for score in resolution.scores]
    assert pairs == [("paddleocr-vl", "glm-ocr"), ("paddleocr-vl", "base"), ("glm-ocr", "base")]


def test_resolve_prefers_the_best_agreeing_pair() -> None:
    near = TEXT.replace("합성", "함성")
    resolution = resolve({"base": near, "paddleocr-vl": TEXT, "glm-ocr": TEXT}, PREFERENCE, tau=0.8)
    assert (resolution.selected, resolution.method) == ("paddleocr-vl", "majority")


def summary(**overrides: object) -> PageSummary:
    base: dict[str, object] = {
        "page_no": 1,
        "ocr_score": 0.95,
        "layout_score": 0.9,
        "has_table": False,
        "has_formula": False,
        "char_count": 400,
        "dominant_script": "Latin",
    }
    return PageSummary.model_validate(base | overrides)


SCANNED = ("scanned",)
BORN_DIGITAL: tuple[str, ...] = ()
COVERED = frozenset({"Latin", "Hangul", "Han"})


@pytest.mark.parametrize(
    ("page", "route", "page_summary", "config", "expected"),
    [
        (BORN_DIGITAL, "standard", summary(has_table=True), EscalateConfig(), None),
        (SCANNED, "standard", summary(), EscalateConfig(), None),
        (SCANNED, "standard", summary(has_table=True), EscalateConfig(), "table"),
        (SCANNED, "standard", summary(has_formula=True), EscalateConfig(), "formula"),
        (SCANNED, "standard", summary(ocr_score=0.5), EscalateConfig(), "confidence"),
        (SCANNED, "standard", summary(char_count=3), EscalateConfig(), "characters"),
        (SCANNED, "standard", summary(dominant_script="Devanagari"), EscalateConfig(), "Devanagari"),
        (SCANNED, "standard", summary(), EscalateConfig(mode="vlm-all"), "vlm-all"),
        (BORN_DIGITAL, "force_ocr", summary(has_table=True), EscalateConfig(), "table"),
        (BORN_DIGITAL, "standard", summary(), EscalateConfig(mode="vlm-all"), None),
    ],
)
def test_needs_vlm(
    page: tuple[str, ...],
    route: Route,
    page_summary: PageSummary,
    config: EscalateConfig,
    expected: str | None,
) -> None:
    reason = needs_vlm(page, route, page_summary, config, COVERED)
    if expected is None:
        assert reason is None
    else:
        assert reason is not None
        assert expected in reason


def test_vlm_reasons_lists_every_reason_and_needs_vlm_names_the_first() -> None:
    page = summary(has_table=True, ocr_score=0.5, char_count=3, dominant_script="Devanagari")
    reasons = vlm_reasons(SCANNED, "standard", page, EscalateConfig(), COVERED)
    assert reasons == (
        "a table on an OCR page",
        "OCR confidence 0.5 below 0.8",
        "only 3 characters recognized",
        f"script Devanagari is not covered by {OCR.name}",
    )
    assert needs_vlm(SCANNED, "standard", page, EscalateConfig(), COVERED) == reasons[0]
    assert vlm_reasons(BORN_DIGITAL, "standard", page, EscalateConfig(), COVERED) == ()
    assert vlm_reasons(SCANNED, "standard", summary(ocr_score=None), EscalateConfig(), COVERED) == ()
    assert vlm_reasons(SCANNED, "standard", summary(ocr_score=0.7666666), EscalateConfig(), COVERED) == (
        "OCR confidence 0.767 below 0.8",
    )
