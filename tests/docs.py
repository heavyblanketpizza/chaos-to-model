from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.table.table_data import TableCell, TableData
from docling_core.types.doc.labels import DocItemLabel

PAGE_HEIGHT = 800.0
LEFT, RIGHT = 72.0, 500.0


def prov(page: int, top: float, bottom: float, span: tuple[int, int]) -> ProvenanceItem:
    box = BoundingBox(l=LEFT, t=top, r=RIGHT, b=bottom, coord_origin=CoordOrigin.BOTTOMLEFT)
    return ProvenanceItem(page_no=page, bbox=box, charspan=span)


def two_page_document() -> str:
    document = DoclingDocument(name="fixture")
    document.add_page(page_no=1, size=Size(width=600, height=PAGE_HEIGHT))
    document.add_page(page_no=2, size=Size(width=600, height=PAGE_HEIGHT))
    document.add_text(
        label=DocItemLabel.PAGE_HEADER,
        text="Running Head",
        prov=prov(1, 790, 780, (0, 12)),
        content_layer=ContentLayer.FURNITURE,
    )
    document.add_heading(text="Chapter One", level=1, prov=prov(1, 750, 730, (0, 11)))
    document.add_text(label=DocItemLabel.TEXT, text="First paragraph.", prov=prov(1, 700, 680, (0, 16)))
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=col,
            end_col_offset_idx=col + 1,
        )
        for row, values in enumerate([["Name", "Qty"], ["Apple", "3"]])
        for col, text in enumerate(values)
    ]
    document.add_table(
        data=TableData(num_rows=2, num_cols=2, table_cells=cells), prov=prov(1, 600, 560, (0, 0))
    )
    document.add_formula(text="E = mc^2", prov=prov(1, 500, 480, (0, 8)))
    spanning = document.add_text(
        label=DocItemLabel.TEXT, text="Split across pages.", prov=prov(1, 100, 80, (0, 6))
    )
    spanning.prov.append(prov(2, 750, 730, (6, 19)))
    return document.model_dump_json()


def picture_document() -> str:
    document = DoclingDocument(name="picture")
    document.add_page(page_no=1, size=Size(width=600, height=PAGE_HEIGHT))

    def boxed(left: float, top: float, right: float, bottom: float, length: int) -> ProvenanceItem:
        box = BoundingBox(
            l=left, t=PAGE_HEIGHT - top, r=right, b=PAGE_HEIGHT - bottom, coord_origin=CoordOrigin.BOTTOMLEFT
        )
        return ProvenanceItem(page_no=1, bbox=box, charspan=(0, length))

    picture = document.add_picture(prov=boxed(40, 100, 560, 700, 0))
    caption = "Figure 1. Little Bear under the oak tree."
    item = document.add_text(
        label=DocItemLabel.CAPTION, text=caption, parent=picture, prov=boxed(60, 660, 400, 680, len(caption))
    )
    picture.captions.append(item.get_ref())
    story = "Little Bear found a red balloon in the old oak tree."
    document.add_heading(text=story, parent=picture, prov=boxed(60, 120, 540, 150, len(story)))
    for left, label in ((100, "Jan"), (140, "12")):
        document.add_text(
            label=DocItemLabel.TEXT, text=label, parent=picture, prov=boxed(left, 600, left + 30, 615, 3)
        )
    after = "The next morning, Little Bear walked to the river."
    document.add_text(label=DocItemLabel.TEXT, text=after, prov=boxed(60, 720, 540, 740, len(after)))
    return document.model_dump_json()


def captioned_ebook() -> str:
    document = DoclingDocument(name="ebook")
    chapter = document.add_title(text="The Orchard")
    document.add_text(label=DocItemLabel.TEXT, text="Every spring the stand opened.", parent=chapter)
    caption = document.add_text(label=DocItemLabel.CAPTION, text="Little Bear visits the orchard.")
    document.add_picture(caption=caption, parent=chapter)
    document.add_text(label=DocItemLabel.TEXT, text="The bear came back every week.", parent=chapter)
    return document.model_dump_json()


def native_document() -> str:
    document = DoclingDocument(name="native")
    document.add_heading(text="Chapter One", level=1)
    document.add_text(label=DocItemLabel.TEXT, text="An EPUB paragraph.")
    return document.model_dump_json()


def vlm_document(text: str = "Scanned page: The quick brown fox.", page: int = 2) -> str:
    document = DoclingDocument(name="vlm")
    document.add_page(page_no=page, size=Size(width=600, height=PAGE_HEIGHT))
    zero = BoundingBox(l=0, t=0, r=0, b=0, coord_origin=CoordOrigin.TOPLEFT)
    document.add_text(
        label=DocItemLabel.TEXT,
        text=text,
        prov=ProvenanceItem(page_no=page, bbox=zero, charspan=(0, len(text))),
    )
    return document.model_dump_json()


def spanning_table_document() -> str:
    document = DoclingDocument(name="spans")
    document.add_page(page_no=1, size=Size(width=600, height=PAGE_HEIGHT))

    def cell(  # noqa: PLR0913
        text: str, row: int, col: int, rows: int = 1, cols: int = 1, *, header: bool = False
    ) -> TableCell:
        return TableCell(
            text=text,
            row_span=rows,
            col_span=cols,
            start_row_offset_idx=row,
            end_row_offset_idx=row + rows,
            start_col_offset_idx=col,
            end_col_offset_idx=col + cols,
            column_header=header,
        )

    cells = [
        cell("구분", 0, 0, header=True),
        cell("1월", 0, 1, cols=2, header=True),
        cell("생육과정", 1, 0, rows=2),
        cell("휴면기", 1, 1, cols=2),
        cell("전지  ·\n전정", 2, 1),
        cell("a|b", 2, 2),
    ]
    document.add_table(
        data=TableData(num_rows=3, num_cols=3, table_cells=cells), prov=prov(1, 600, 560, (0, 0))
    )
    return document.model_dump_json()
