import json

from docling_core.types.doc.base import Size
from docling_core.types.doc.document import DoclingDocument

from chaos_to_model.adapters.docling_json import page_sizes


def test_page_sizes_reads_each_page_of_a_docling_document() -> None:
    document = DoclingDocument(name="sized")
    document.add_page(page_no=1, size=Size(width=595.2756, height=841.8898))
    document.add_page(page_no=7, size=Size(width=297.6, height=420.96))
    pages = json.dumps(json.loads(document.model_dump_json())["pages"])
    assert page_sizes(pages) == {1: (595.2756, 841.8898), 7: (297.6, 420.96)}


def test_a_document_without_pages_has_no_sizes() -> None:
    assert page_sizes(None) == {}
    assert page_sizes("{}") == {}
