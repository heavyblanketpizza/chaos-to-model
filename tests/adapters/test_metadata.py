import zipfile
from pathlib import Path

import pytest

from chaos_to_model.adapters import metadata
from chaos_to_model.adapters.metadata import EmbeddedMetadata, Signal, read_metadata
from chaos_to_model.adapters.pdfmeta import NoXmp, document_xmp
from chaos_to_model.adapters.sniff import MediaType
from tests import corpus
from tests.pdfs import make_pdf

XMP = (
    '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/" xmlns:tdm="http://www.w3.org/ns/tdmrep/" '
    'xmpRights:Marked="True" tdm:reservation="1">'
    '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">An XMP Title</rdf:li></rdf:Alt></dc:title>'
    "<dc:creator><rdf:Seq><rdf:li>Ada Lovelace</rdf:li>"
    "<rdf:li>Charles Babbage</rdf:li></rdf:Seq></dc:creator>"
    '<dc:rights><rdf:Alt><rdf:li xml:lang="x-default">© 1843 Ada</rdf:li></rdf:Alt></dc:rights>'
    "<tdm:policy>https://example.org/policy.json</tdm:policy>"
    "<xmpRights:WebStatement>https://creativecommons.org/licenses/by/4.0/</xmpRights:WebStatement>"
    "</rdf:Description>"
)


def test_pdf_info_and_xmp(tmp_path: Path) -> None:
    path = corpus.xmp_pdf(tmp_path / "x.pdf", XMP, {"Title": "Info Title", "Author": "Info Author"})
    found = read_metadata(path, MediaType.PDF)
    assert (found.title, found.authors) == ("An XMP Title", ("Ada Lovelace", "Charles Babbage"))
    assert set(found.signals) == {
        Signal("rights_marked", "true", "pdf-xmp"),
        Signal("tdm_reservation", "1", "pdf-xmp"),
        Signal("tdm_policy", "https://example.org/policy.json", "pdf-xmp"),
        Signal("license", "https://creativecommons.org/licenses/by/4.0/", "pdf-xmp"),
        Signal("copyright", "© 1843 Ada", "pdf-xmp"),
    }
    assert found.errors == ()


def test_pdf_info_alone(tmp_path: Path) -> None:
    path = corpus.xmp_pdf(tmp_path / "info.pdf", "", {"Title": "Info Title", "Author": "Info Author"})
    found = read_metadata(path, MediaType.PDF)
    assert (found.title, found.authors, found.signals) == ("Info Title", ("Info Author",), ())


DC = 'xmlns:dc="http://purl.org/dc/elements/1.1/"'
XMP_BASIC = 'xmlns:xmp="http://ns.adobe.com/xap/1.0/"'


def creator(name: str) -> str:
    return (
        f'<rdf:Description rdf:about="" {DC}>'
        f"<dc:creator><rdf:Seq><rdf:li>{name}</rdf:li></rdf:Seq></dc:creator></rdf:Description>"
    )


def test_document_xmp_prefers_catalog_stream(tmp_path: Path) -> None:
    data = make_pdf(["Page"], xmp=creator("김가람"), image_xmp=creator("Photographer"))
    assert data.index(b"Photographer") < data.index("김가람".encode()), "the image's packet is first"
    found = read_metadata(corpus.write(tmp_path / "novel.pdf", data), MediaType.PDF)
    assert found.authors == ("김가람",)
    assert found.errors == ()


def test_an_images_packet_is_never_the_documents_metadata(tmp_path: Path) -> None:
    image = (
        f'<rdf:Description rdf:about="" {DC}><dc:title>IMG_0042</dc:title>'
        "<dc:creator><rdf:Seq><rdf:li>Photographer</rdf:li></rdf:Seq></dc:creator></rdf:Description>"
    )
    info = {"Title": "Real Title", "Author": "Real Author"}
    path = corpus.write(tmp_path / "scan.pdf", make_pdf(["Page"], info=info, image_xmp=image))
    assert document_xmp(path) is NoXmp.ABSENT
    found = read_metadata(path, MediaType.PDF)
    assert (found.title, found.authors, found.errors) == ("Real Title", ("Real Author",), ())


def test_the_packet_scan_rescues_a_file_pypdf_cannot_read(tmp_path: Path) -> None:
    data = make_pdf(["Page"], xmp=creator("김가람"))
    path = corpus.write(tmp_path / "truncated.pdf", data[: data.rindex(b"startxref") - 300])
    assert document_xmp(path) is NoXmp.UNREADABLE
    assert read_metadata(path, MediaType.PDF).authors == ("김가람",)


def test_hints_read_from_hancom_like_info(tmp_path: Path) -> None:
    info = {
        "Title": "홍계월전",
        "Author": "김가람",
        "Creator": "Hwp 2020 11.0.0.5178",
        "Producer": "Hancom PDF 1.3.0.538",
        "CreationDate": "D:20200115093000+09'00'",
        "ModDate": "D:20200116101500+09'00'",
        "Subject": "소설",
        "Keywords": "history, pamphlets;한국 ; ,",
    }
    found = read_metadata(corpus.write(tmp_path / "hancom.pdf", make_pdf(["Page"], info=info)), MediaType.PDF)
    assert (found.title, found.authors) == ("홍계월전", ("김가람",))
    assert (found.creator_tool, found.producer) == ("Hwp 2020 11.0.0.5178", "Hancom PDF 1.3.0.538")
    assert (found.created, found.modified) == ("2020-01-15T09:30:00+09:00", "2020-01-16T10:15:00+09:00")
    assert (found.subject, found.keywords) == ("소설", ("history", "pamphlets", "한국"))


def test_xmp_hints_come_before_info_and_info_fills_the_gaps(tmp_path: Path) -> None:
    xmp = (
        f'<rdf:Description rdf:about="" {DC} {XMP_BASIC} '
        'xmlns:pdf="http://ns.adobe.com/pdf/1.3/" xmp:CreatorTool="Writer 7" pdf:Producer="LibreOffice 7" '
        'xmp:CreateDate="2021-02-03T04:05:06+09:00" pdf:Keywords="alpha, beta">'
        "<xmp:ModifyDate>2021-03-04T05:06:07+09:00</xmp:ModifyDate>"
        "<dc:description><rdf:Alt>"
        '<rdf:li xml:lang="x-default">An XMP subject</rdf:li></rdf:Alt></dc:description>'
        "</rdf:Description>"
    )
    info = {"Creator": "Info Tool", "Producer": "Info Producer", "CreationDate": "D:2001", "Keywords": "info"}
    path = corpus.write(tmp_path / "both.pdf", make_pdf(["Page"], info=info, xmp=xmp))
    found = read_metadata(path, MediaType.PDF)
    assert (found.creator_tool, found.producer) == ("Writer 7", "LibreOffice 7")
    assert (found.created, found.modified) == ("2021-02-03T04:05:06+09:00", "2021-03-04T05:06:07+09:00")
    assert (found.subject, found.keywords) == ("An XMP subject", ("alpha", "beta"))


def test_epub_package_metadata(tmp_path: Path) -> None:
    path = corpus.epub(
        tmp_path / "book.epub",
        metadata=(
            "<dc:creator>Ada Lovelace</dc:creator><dc:publisher>Example Press</dc:publisher>"
            "<dc:date>1843</dc:date><dc:identifier>urn:isbn:9783161484100</dc:identifier>"
            "<dc:rights>Public domain in the USA.</dc:rights>"
            '<meta property="tdm:reservation">1</meta><meta name="tdm:policy" content="https://example.org/p"/>'
        ),
    )
    found = read_metadata(path, MediaType.EPUB)
    assert found == EmbeddedMetadata(
        title="Fixture Book",
        authors=("Ada Lovelace",),
        publisher="Example Press",
        issued="1843",
        language="en",
        identifiers=("urn:uuid:1", "urn:isbn:9783161484100"),
        signals=(
            Signal("copyright", "Public domain in the USA.", "epub-opf"),
            Signal("tdm_reservation", "1", "epub-opf"),
            Signal("tdm_policy", "https://example.org/p", "epub-opf"),
        ),
        errors=(),
    )


def test_docx_core_properties(tmp_path: Path) -> None:
    import docx as python_docx  # noqa: PLC0415

    document = python_docx.Document()
    document.core_properties.title = "Quarterly Notes"
    document.core_properties.author = "Grace Hopper"
    document.core_properties.language = "en-US"
    document.add_paragraph("Body.")
    document.save(str(tmp_path / "notes.docx"))
    found = read_metadata(tmp_path / "notes.docx", MediaType.DOCX)
    assert (found.title, found.authors, found.language) == ("Quarterly Notes", ("Grace Hopper",), "en-US")


def test_html_head(tmp_path: Path) -> None:
    head = (
        '<title> A Page </title><meta name="author" content="Ada">'
        '<meta name="tdm-reservation" content="1"><meta name="tdm-policy" content="https://example.org/p">'
        '<meta name="robots" content="index, noai, noimageai">'
        '<link rel="license" href="https://creativecommons.org/publicdomain/zero/1.0/">'
    )
    found = read_metadata(corpus.html_page(tmp_path / "page.html", head), MediaType.HTML)
    assert (found.title, found.authors, found.language) == ("A Page", ("Ada",), "en")
    assert found.signals == (
        Signal("tdm_reservation", "1", "html-meta"),
        Signal("tdm_policy", "https://example.org/p", "html-meta"),
        Signal("robots", "index, noai, noimageai", "html-meta"),
        Signal("license", "https://creativecommons.org/publicdomain/zero/1.0/", "html-meta"),
    )


def test_exif(tmp_path: Path) -> None:
    path = corpus.exif_jpeg(tmp_path / "photo.jpg", artist="Ansel", copyright_notice="Copyright 1942 Ansel")
    found = read_metadata(path, MediaType.JPEG)
    assert (found.authors, found.signals) == (
        ("Ansel",),
        (Signal("copyright", "Copyright 1942 Ansel", "exif"),),
    )


def test_malformed_xml_is_an_error_entry_not_an_exception(tmp_path: Path) -> None:
    found = read_metadata(corpus.epub(tmp_path / "bad.epub", metadata="<dc:creator>unclosed"), MediaType.EPUB)
    assert found.title is None
    assert len(found.errors) == 1
    assert found.errors[0].startswith("epub-opf:")


def test_xml_entities_are_not_expanded(tmp_path: Path) -> None:
    bomb = '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;">]>'
    path = tmp_path / "bomb.epub"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr(
            "META-INF/container.xml",
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="content.opf"/></rootfiles></container>',
        )
        archive.writestr(
            "content.opf", f"<?xml version='1.0'?>{bomb}<package><metadata>&lol2;</metadata></package>"
        )
    found = read_metadata(path, MediaType.EPUB)
    assert len(found.errors) == 1
    assert "EntitiesForbidden" in found.errors[0]


def test_odf_meta(tmp_path: Path) -> None:
    path = tmp_path / "notes.odt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        archive.writestr(
            "meta.xml",
            '<office:document-meta xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0"><office:meta>'
            "<dc:title>Field Notes</dc:title><meta:initial-creator>Rosalind Franklin</meta:initial-creator>"
            "<dc:language>en-GB</dc:language></office:meta></office:document-meta>",
        )
    found = read_metadata(path, MediaType.ODT)
    assert (found.title, found.authors, found.language) == ("Field Notes", ("Rosalind Franklin",), "en-GB")


def test_formats_without_metadata(tmp_path: Path) -> None:
    path = corpus.write(tmp_path / "note.md", "# Note\n\nText.")
    assert read_metadata(path, MediaType.MARKDOWN) == EmbeddedMetadata()


def test_unreadable_file_is_an_error_entry(tmp_path: Path) -> None:
    found = read_metadata(corpus.write(tmp_path / "broken.epub", b"PK\x03\x04 not a zip"), MediaType.EPUB)
    assert len(found.errors) == 1
    assert found.errors[0].startswith("epub-opf:")


def test_oversized_package_parts_are_refused_unread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metadata, "MAX_PART_BYTES", 200)
    found = read_metadata(corpus.epub(tmp_path / "book.epub"), MediaType.EPUB)
    assert found.title is None
    assert len(found.errors) == 1
    assert "larger than" in found.errors[0]
