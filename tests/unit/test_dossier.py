from dataclasses import replace
from typing import Any

from chaos_to_model.core.curation import SEPARATOR
from chaos_to_model.stages.describe.dossier import DocumentView, page_texts, render
from chaos_to_model.store.rows import BlockRow, CatalogRow, PageStart
from tests import factories


def on(page: int, text: str) -> BlockRow:
    return across(text, (page, 0))


def across(text: str, *starts: tuple[int, int]) -> BlockRow:
    return factories.block_row(0, text).model_copy(
        update={
            "pages": tuple(sorted({page for page, _ in starts})),
            "page_starts": tuple(PageStart(page=page, start=start) for page, start in starts),
        }
    )


def catalog(**update: Any) -> CatalogRow:
    return factories.catalog_row().model_copy(update=update)


def make_view(blocks: list[BlockRow] | None = None, *, page_chars: int = 2000, **update: Any) -> DocumentView:
    paginated = update.pop("paginated", True)
    view = DocumentView(
        media_type="pdf",
        names=("홍계월전",),
        pages=page_texts(blocks or [], paginated=paginated, page_chars=page_chars),
        paginated=paginated,
        language="ko",
        language_share=0.97,
        catalog=catalog(),
        headings=(),
        web_off=None,
    )
    return replace(view, **update)


def test_page_texts_split_cross_page_block() -> None:
    blocks = [on(1, "홍계월전"), across("끝나는 문장 이어지는 문장", (1, 0), (2, 7)), on(2, "둘째 쪽입니다.")]
    assert page_texts(blocks, paginated=True, page_chars=2000) == (
        ("홍계월전" + SEPARATOR + "끝나는 문장",),
        ("이어지는 문장" + SEPARATOR + "둘째 쪽입니다.",),
    )


COVER = [on(1, "홍계월전"), on(1, "작자 미상 고전소설")]
COLOPHON = [on(2, "지은이 김가람"), on(2, "펴낸곳 (주)가상출판"), on(2, "2021년 3월 15일 초판 1쇄 발행")]

GOLDEN = """\
Document  홍계월전 · pdf · 2 pages · language ko (97%)
In the file  title: 홍계월전 (embedded) | author: 김가람 | publisher: 가상출판 | date: 2021-03-15 | subject: missing |
             keywords: history, pamphlets | made with: Hwp 2020 11.0.0.5178 / Hancom PDF 1.3.0.538 | created: 2019-05-01T09:00:00+09:00 | modified: missing
Found in the text  ISBN 9783161484100
Metadata pages  likely: 2
Contents  홍계월전 · 차례
Web  available: search and open pages
Page 1 of 2  홍계월전

작자 미상 고전소설  (This page is shown in full; do not read it again.)
Page 2 of 2  지은이 김가람

펴낸곳 (주)가상출판

2021년 3월 15일 초판 1쇄 발행
Task  Find this document's metadata, then call submit.\
"""  # noqa: E501


def test_dossier_layout_golden() -> None:
    view = make_view(
        [*COVER, *COLOPHON],
        catalog=catalog(
            title="홍계월전", authors=("김가람",), publisher="가상출판", issued="2021-03-15", language="ko"
        ),
        headings=("홍계월전", "차례"),
    )
    assert render(view) == GOLDEN


def test_dossier_empty_document() -> None:
    for view in (make_view([]), make_view([on(1, " "), on(2, " ")])):
        text = render(view)
        assert "No text could be read from this document." in text
        assert "Page 1 of" not in text
        assert "홍계월전" in text.splitlines()[0]
        assert "made with: Hwp 2020 11.0.0.5178 / Hancom PDF 1.3.0.538" in text
        assert "Web  available: search and open pages" in text
        assert text.endswith("Task  Find this document's metadata, then call submit.")
