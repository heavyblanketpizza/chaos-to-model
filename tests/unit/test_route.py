import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.config import ProfileConfig
from chaos_to_model.stages.profile import PageFlag, decide
from chaos_to_model.store.rows import PageFeatures

CONFIG = ProfileConfig()


DEFAULT = PageFeatures(
    char_count=900,
    text_area_ratio=0.3,
    image_area_ratio=0.0,
    image_count=0,
    replacement_char_ratio=0.0,
    script_hist=(),
    invisible_chars=0,
    offpage_chars=0,
    tiny_font_chars=0,
)


def features(**overrides: float) -> PageFeatures:
    merged: dict[str, object] = {**DEFAULT.model_dump(), **overrides}
    return PageFeatures.model_validate(merged)


@pytest.mark.parametrize(
    ("page", "flags", "route"),
    [
        (features(), set[PageFlag](), "standard"),
        (features(char_count=0, image_area_ratio=1.0, image_count=1), {PageFlag.SCANNED}, "standard"),
        (features(char_count=10, image_area_ratio=0.9, image_count=1), {PageFlag.SCANNED}, "standard"),
        (features(char_count=900, image_area_ratio=0.9, image_count=1), set[PageFlag](), "standard"),
        (features(replacement_char_ratio=0.2), {PageFlag.GARBLED_TEXT_LAYER}, "force_ocr"),
        (features(char_count=10, replacement_char_ratio=0.9), set[PageFlag](), "standard"),
        (features(invisible_chars=40), {PageFlag.HIDDEN_INVISIBLE}, "standard"),
        (features(offpage_chars=5), {PageFlag.HIDDEN_OFFPAGE}, "standard"),
        (features(tiny_font_chars=20), {PageFlag.HIDDEN_TINYFONT}, "standard"),
    ],
)
def test_decide(page: PageFeatures, flags: set[PageFlag], route: str) -> None:
    decided_flags, decided_route, reason = decide(page, CONFIG)
    assert decided_flags == flags
    assert decided_route == route
    assert reason


def test_hidden_text_can_force_ocr_outright() -> None:
    flags, route, reason = decide(features(invisible_chars=40), ProfileConfig(force_ocr_on_hidden=True))
    assert (flags, route) == ({PageFlag.HIDDEN_INVISIBLE}, "force_ocr")
    assert "hidden" in reason


def test_garbled_reason_names_the_ratio() -> None:
    assert "20%" in decide(features(replacement_char_ratio=0.2), CONFIG)[2]


_counts = st.integers(min_value=0, max_value=10**6)
_ratios = st.floats(min_value=0.0, max_value=1.0)
_pages = st.builds(
    PageFeatures,
    char_count=_counts,
    text_area_ratio=_ratios,
    image_area_ratio=_ratios,
    image_count=_counts,
    replacement_char_ratio=_ratios,
    script_hist=st.just(()),
    invisible_chars=_counts,
    offpage_chars=_counts,
    tiny_font_chars=_counts,
)


@given(_pages)
def test_decide_total(page: PageFeatures) -> None:
    flags, route, reason = decide(page, CONFIG)
    assert route in {"standard", "force_ocr"}
    assert flags <= set(PageFlag)
    assert reason
