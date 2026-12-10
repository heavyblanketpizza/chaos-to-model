import json
from pathlib import Path

import pytest
from reportlab.pdfbase.pdfmetrics import stringWidth

from chaos_to_model.adapters.docling import DoclingAdapter
from chaos_to_model.adapters.docling_json import page_sizes
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.stages.flatten import flatten
from tests import factories
from tests.factories import PRODUCER
from tests.pdfs import turned_pdf

pytestmark = pytest.mark.docling

LINE = "A landscape page, stored portrait and set upright by its Rotate entry."


def test_a_rotated_page_is_measured_as_it_is_shown(tmp_path: Path, adapter: DoclingAdapter) -> None:
    pdf = tmp_path / "turned.pdf"
    pdf.write_bytes(turned_pdf(LINE))
    conversion = adapter.convert(pdf, MediaType.PDF, page_range=None, full_page_ocr=False)
    [(width, height)] = page_sizes(json.dumps(json.loads(conversion.document_json)["pages"])).values()
    assert (round(width), round(height)) == (842, 595)
    parse, step = factories.parse_row(), factories.step("flatten")
    [element] = flatten(conversion.document_json, parse=parse, producer=PRODUCER, step=step)
    assert element.text == LINE
    assert element.bbox is not None
    left, top, right, bottom = element.bbox.l, element.bbox.t, element.bbox.r, element.bbox.b
    assert left == pytest.approx(72, abs=0.01)
    assert top < 100 < bottom
    assert right - left == pytest.approx(stringWidth(LINE, "Helvetica", 12), abs=0.01)
