import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.core.curation import AIPREF_VOCABULARY
from chaos_to_model.stages.catalog import HEAD_BLOCKS, TAIL_BLOCKS, aipref_of, opted_out, text_signals, window
from chaos_to_model.store.rows import Identifier, RightsSignal

GUTENBERG = (
    "This eBook is for the use of anyone anywhere in the United States and most other parts of the world at "
    "no cost and with almost no restrictions whatsoever. It is in the public domain in the United States. "
    "Project Gutenberg"
)


def signal(kind: str, value: str, source: str = "text") -> RightsSignal:
    return RightsSignal.model_validate({"kind": kind, "value": value, "source": source})


def test_text_signals_find_isbns_licenses_and_copyright() -> None:
    blocks = [
        "홍계월전, translated by Jane Doe. ⓒ 2021 가상출판. All rights reserved.",
        "ISBN 978-3-16-148410-0",
        "This work is licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).",
        "Dedicated with CC0: https://creativecommons.org/publicdomain/zero/1.0/",
        "Library of Congress Control Number: 2001-000002. OCLC 12345678",
    ]
    identifiers, signals = text_signals(blocks)
    assert identifiers == (
        Identifier(scheme="isbn", value="9783161484100"),
        Identifier(scheme="lccn", value="2001000002"),
        Identifier(scheme="oclc", value="12345678"),
    )
    assert signals == (
        signal("copyright", "ⓒ 2021 가상출판. All rights reserved."),
        signal("license", "CC-BY-4.0"),
        signal("license", "CC0-1.0"),
    )


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("licensed CC BY-SA 4.0", "license", "CC-BY-SA-4.0"),
        ("https://creativecommons.org/licenses/by-nc-nd/3.0/deed.en", "license", "CC-BY-NC-ND-3.0"),
        ("CC-BY-NC 2.0 applies", "license", "CC-BY-NC-2.0"),
        (GUTENBERG, "public_domain", "Project Gutenberg"),
        ("https://creativecommons.org/publicdomain/mark/1.0/", "public_domain", "Public Domain Mark 1.0"),
        ("작성하여 '공공누리 3유형'으로 개방한 저작물로", "license", "KOGL Type 3"),
        ("공공누리 제1유형: 출처표시", "license", "KOGL Type 1"),
        ("Licensed under KOGL Type 4", "license", "KOGL Type 4"),
        ("※ 앞표지의 공공누리유형의 조건에 따라 이용할 수 있습니다.", "license", "KOGL"),
    ],
)
def test_a_notice_in_the_text_is_one_signal(text: str, kind: str, value: str) -> None:
    assert text_signals([text])[1] == (signal(kind, value),)


def test_an_isbn_label_and_its_number_may_be_blocks_or_cells_of_their_own() -> None:
    colophon = ["발행처 농촌진흥청", "ISBN", "978-89-480-5694-5 94520", "978-89-480-1772-4(세트)"]
    assert text_signals(colophon)[0] == (Identifier(scheme="isbn", value="9788948056945"),)
    table = "| 발행처 | 농촌진흥청 기술보급과 063-238-0975 |\n| ISBN | 978-89-480-7124-5 95520 |"
    assert text_signals([table])[0] == (Identifier(scheme="isbn", value="9788948071245"),)


def test_the_window_holds_the_first_and_last_blocks_and_every_block_on_the_first_pages() -> None:
    contents = [(3,)] * 150
    pages = [(1,), (2,), *contents, (5,), *([(9,)] * 300)]
    chosen = window(pages)
    assert len(pages) - 300 - 1 in chosen
    assert set(range(HEAD_BLOCKS)) <= set(chosen)
    assert set(range(len(pages) - TAIL_BLOCKS, len(pages))) <= set(chosen)
    assert all(
        pages[index][0] <= 6 or index < HEAD_BLOCKS or index >= len(pages) - TAIL_BLOCKS for index in chosen
    )
    assert window([()] * 100) == [*range(HEAD_BLOCKS), *range(100 - TAIL_BLOCKS, 100)]


def test_plain_text_has_no_signals() -> None:
    assert text_signals(["Hong Gye-wol passed the state examination."]) == ((), ())


@pytest.mark.parametrize(
    ("signals", "expected"),
    [
        ([signal("tdm_reservation", "1", "epub-opf")], True),
        ([signal("tdm_reservation", "0", "epub-opf")], False),
        ([signal("ai_training", "notAllowed", "c2pa")], True),
        ([signal("ai_generative_training", "constrained", "c2pa")], True),
        ([signal("ai_training", "allowed", "c2pa")], False),
        ([signal("data_mining", "notAllowed", "c2pa")], False),
        ([signal("robots", "index, noai, noimageai", "html-meta")], True),
        ([signal("robots", "noimageai", "html-meta")], False),
        ([signal("license", "CC-BY-4.0")], False),
        ([], False),
    ],
)
def test_opted_out(signals: list[RightsSignal], *, expected: bool) -> None:
    assert opted_out(signals) is expected


@pytest.mark.parametrize(
    ("signals", "expected"),
    [
        ([signal("tdm_reservation", "1", "epub-opf")], ("n", None)),
        ([signal("ai_training", "allowed", "c2pa")], ("y", None)),
        ([signal("ai_generative_training", "allowed", "c2pa")], ("y", None)),
        ([signal("ai_training", "allowed", "c2pa"), signal("tdm_reservation", "1", "pdf-xmp")], ("n", None)),
        (
            [
                signal("ai_training", "allowed", "c2pa"),
                signal("ai_generative_training", "notAllowed", "c2pa"),
            ],
            ("n", None),
        ),
        ([signal("tdm_reservation", "0", "epub-opf")], (None, None)),
        ([signal("ai_inference", "notAllowed", "c2pa")], (None, "n")),
        ([signal("ai_inference", "constrained", "c2pa")], (None, "n")),
        ([signal("ai_inference", "allowed", "c2pa")], (None, "y")),
        ([signal("robots", "noai", "html-meta")], ("n", None)),
        ([], (None, None)),
    ],
)
def test_aipref_mapping(signals: list[RightsSignal], expected: tuple[str | None, str | None]) -> None:
    preferences = aipref_of(signals)
    assert (preferences.train_ai, preferences.ai_use) == expected
    assert preferences.search is None
    assert preferences.vocabulary == AIPREF_VOCABULARY == "draft-ietf-aipref-vocab-08"


_SIGNALS = st.lists(
    st.builds(
        signal,
        st.sampled_from(
            ["tdm_reservation", "ai_training", "ai_generative_training", "ai_inference", "robots"]
        ),
        st.sampled_from(["1", "0", "allowed", "notAllowed", "constrained", "noai", "index"]),
    ),
    max_size=4,
)


@given(_SIGNALS)
def test_train_ai_is_no_exactly_when_opted_out(signals: list[RightsSignal]) -> None:
    assert (aipref_of(signals).train_ai == "n") is opted_out(signals)
