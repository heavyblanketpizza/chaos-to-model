import base64
import io
import re
from dataclasses import replace
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from defusedxml import ElementTree
from pikepdf import Pdf
from pypdf import PdfReader

from chaos_to_model.adapters.metadata import read_metadata
from chaos_to_model.adapters.pdfmeta import (
    PdfMetadata,
    Readback,
    Update,
    document_xmp,
    incremental_update,
    plan_update,
    read_back,
)
from chaos_to_model.adapters.sniff import MediaType
from tests.pdfs import make_pdf

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
DC = "http://purl.org/dc/elements/1.1/"
META = PdfMetadata(
    title="홍계월전",
    authors=("김가람",),
    contributors=("Jane Doe",),
    publisher="가상출판",
    issued="2014-05-19",
    language="ko",
)
NULLS = PdfMetadata(title=None, authors=(), contributors=(), publisher=None, issued=None, language=None)
FORMS = pytest.mark.parametrize("xref_stream", [False, True], ids=["classic", "xref-stream"])


def dc(body: str, *, about: str = "") -> str:
    return f'<rdf:Description rdf:about="{about}" xmlns:dc="{DC}">{body}</rdf:Description>'


def title(text: str) -> str:
    return dc(f'<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{text}</rdf:li></rdf:Alt></dc:title>')


def creator(name: str) -> str:
    return dc(f"<dc:creator><rdf:Seq><rdf:li>{name}</rdf:li></rdf:Seq></dc:creator>")


def edition(tmp_path: Path, original: bytes, metadata: PdfMetadata = META) -> Path:
    path = tmp_path / "edition.pdf"
    path.write_bytes(original + incremental_update(original, metadata))
    return path


def qpdf_problems(data: bytes) -> list[str]:
    with Pdf.open(io.BytesIO(data)) as pdf:
        problems = pdf.check_pdf_syntax()
    return [re.sub(r"<_io\.BytesIO object at 0x[0-9a-f]+>", "<stream>", problem) for problem in problems]


def last_startxref(data: bytes) -> int:
    return int(re.findall(rb"startxref\s+(\d+)", data)[-1])


def properties(packet: bytes) -> dict[str, list[tuple[str, list[str]]]]:
    root = ElementTree.fromstring(packet[packet.index(b"<x:xmpmeta") : packet.rindex(b"</x:xmpmeta>") + 12])
    found: dict[str, list[tuple[str, list[str]]]] = {}
    for description in root.iter(f"{{{RDF}}}Description"):
        for child in description:
            container = next(iter(child), None)
            items = [] if container is None else [item.text or "" for item in container]
            found.setdefault(child.tag, []).append(("" if container is None else container.tag, items))
    return found


@FORMS
def test_original_is_prefix(*, xref_stream: bool) -> None:
    original = make_pdf(
        ["첫 페이지", "둘째 페이지"],
        info={"Title": "Untitled", "Creator": "Hwp 2018"},
        xref_stream=xref_stream,
    )
    update = incremental_update(original, META)
    written = original + update
    assert not update.startswith(b"%PDF")
    assert update.endswith(b"%%EOF\n")
    assert written.count(b"%%EOF") == original.count(b"%%EOF") + 1
    assert (b"/Type /XRef" in update) is xref_stream
    assert (b"\nxref\n" in update) is not xref_stream
    assert int(re.findall(rb"/Prev (\d+)", update)[-1]) == last_startxref(original)
    with Pdf.open(io.BytesIO(original)) as pdf:
        number, generation = pdf.Root.objgen
    assert re.search(rb"(?m)^%d %d obj$" % (number, generation), update), "the catalog keeps its number"
    reader = PdfReader(io.BytesIO(written), strict=True)
    assert len(reader.pages) == 2
    assert reader.metadata is not None
    assert (reader.metadata.title, reader.metadata["/Creator"]) == ("홍계월전", "Hwp 2018")


def test_korean_values_read_back(tmp_path: Path) -> None:
    original = make_pdf(
        ["홍계월전\n작자 미상 고전소설", "2"], info={"Title": "제목 없음", "Author": "Administrator"}
    )
    authors = PdfMetadata(
        title="홍계월전",
        authors=("김가람", "Jane Doe"),
        contributors=("이하늘",),
        publisher="가상출판",
        issued="2014-05-19",
        language="ko",
    )
    path = edition(tmp_path, original, authors)
    with pdfium.PdfDocument(path) as document:
        assert len(document) == 2
        info = document.get_metadata_dict(skip_empty=True)
        assert (info["Title"], info["Author"]) == ("홍계월전", "김가람; Jane Doe")
    reader = PdfReader(path, strict=True)
    assert reader.metadata is not None
    assert (reader.metadata.title, reader.metadata.author) == ("홍계월전", "김가람; Jane Doe")
    xmp = reader.xmp_metadata
    assert xmp is not None
    assert (xmp.dc_creator, xmp.dc_contributor) == (["김가람", "Jane Doe"], ["이하늘"])
    assert (xmp.dc_publisher, xmp.dc_language) == (["가상출판"], ["ko"])
    assert read_back(path) == Readback(
        pages=2, title="홍계월전", author="김가람; Jane Doe", xmp_title="홍계월전"
    )
    found = read_metadata(path, MediaType.PDF)
    assert (found.title, found.authors, found.publisher) == ("홍계월전", ("김가람", "Jane Doe"), "가상출판")
    assert (found.issued, found.language, found.errors) == ("2014-05-19", "ko", ())


def test_null_author_removed(tmp_path: Path) -> None:
    info = {"Title": "Report", "Author": "Administrator", "Producer": "Hancom PDF 1.3.0.538"}
    original = make_pdf(["Page"], info=info, xmp=creator("Administrator"))
    path = edition(tmp_path, original, replace(NULLS, title="Report"))
    reader = PdfReader(path, strict=True)
    assert reader.metadata is not None
    assert "/Author" not in reader.metadata
    assert reader.metadata["/Producer"] == "Hancom PDF 1.3.0.538", "other keys stay"
    with pdfium.PdfDocument(path) as document:
        assert "Author" not in document.get_metadata_dict(skip_empty=True)
    xmp = document_xmp(path)
    assert isinstance(xmp, bytes)
    assert b"Administrator" not in xmp
    assert f"{{{DC}}}creator" not in properties(xmp)
    assert read_back(path) == Readback(pages=1, title="Report", author=None, xmp_title="Report")


@FORMS
@pytest.mark.parametrize(
    "info", [None, {"Title": "Untitled", "Author": "Administrator"}], ids=["no-info", "info"]
)
def test_qpdf_reports_no_warnings(*, xref_stream: bool, info: dict[str, str] | None) -> None:
    original = make_pdf(["Page"], info=info, xmp=title("Untitled") if info else None, xref_stream=xref_stream)
    assert qpdf_problems(original) == []
    assert qpdf_problems(original + incremental_update(original, META)) == []
    assert qpdf_problems(original + incremental_update(original, NULLS)) == []


def test_plan_refuses_encrypted_signed_and_pdfa_files(tmp_path: Path) -> None:
    def plan(original: bytes) -> Update:
        path = tmp_path / "original.pdf"
        path.write_bytes(original)
        return plan_update(path, META)

    assert plan(make_pdf(["Page"], encrypt_owner=True)).refused == "encrypted"
    assert plan(make_pdf(["Page"], signed=True)).refused == "signed"
    assert plan(make_pdf(["Page"], pdfa=True)).refused == "PDF/A"
    assert plan(make_pdf(["Page"], pdfa=True, xref_stream=True)).refused == "PDF/A"
    original = make_pdf(["Page"], info={"Title": "T"}, xmp=title("T"), xref_stream=True)
    planned = plan(original)
    assert (base64.b64decode(planned.appended or ""), planned.refused, planned.replaced_xmp) == (
        incremental_update(original, META),
        None,
        False,
    )
    assert Update.model_validate(planned.model_dump(mode="json")) == planned
    unreadable = plan(make_pdf(["Page"], xmp="<x:xmpmeta>&nbsp;</x:xmpmeta>"))
    assert (unreadable.refused, unreadable.replaced_xmp) == (None, True)
