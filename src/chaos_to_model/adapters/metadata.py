import mmap
import re
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, fields
from functools import partial
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, cast
from xml.etree.ElementTree import Element, ParseError

import pypdfium2 as pdfium
from defusedxml import DefusedXmlException, ElementTree
from PIL import Image, UnidentifiedImageError

from chaos_to_model.adapters.images import open_image
from chaos_to_model.adapters.pdfmeta import NoXmp, document_xmp, xmp_packets
from chaos_to_model.adapters.sniff import MediaType

_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_DC = "http://purl.org/dc/elements/1.1/"
_XMP_BASIC = "http://ns.adobe.com/xap/1.0/"
_XMP_PDF = "http://ns.adobe.com/pdf/1.3/"
_XMP_RIGHTS = "http://ns.adobe.com/xap/1.0/rights/"
_TDM = "http://www.w3.org/ns/tdmrep/"
_OPF = "http://www.idpf.org/2007/opf"
_CONTAINER = "urn:oasis:names:tc:opendocument:xmlns:container"
_ODF_META = "urn:oasis:names:tc:opendocument:xmlns:meta:1.0"
_MAX_XMP_PACKETS = 16
MAX_PART_BYTES = 8 << 20
_HTML_HEAD_BYTES = 1 << 20
_MAX_ERROR = 300
_EXIF_ARTIST, _EXIF_COPYRIGHT = 0x013B, 0x8298
_WHITESPACE = re.compile(r"\s+")
_KEYWORD_SEPARATORS = re.compile(r"[,;]")
_MAX_SUBJECT, _MAX_KEYWORDS, _MAX_KEYWORD = 300, 20, 100
_PDF_DATE = re.compile(
    r"(?:D:)?(?P<year>\d{4})(?:(?P<month>0[1-9]|1[0-2])(?:(?P<day>0[1-9]|[12]\d|3[01])"
    r"(?:(?P<hour>[01]\d|2[0-3])(?:(?P<minute>[0-5]\d)(?P<second>[0-5]\d)?)?)?)?)?"
    r"(?:(?P<utc>Z)(?:00'?(?:00'?)?)?|(?P<sign>[+-])(?P<zone_hours>[01]\d|2[0-3])'?(?:(?P<zone_minutes>[0-5]\d)'?)?)?"
)


@dataclass(frozen=True, slots=True)
class Signal:
    kind: str
    value: str
    source: str


@dataclass(frozen=True, slots=True)
class EmbeddedMetadata:
    title: str | None = None
    authors: tuple[str, ...] = ()
    publisher: str | None = None
    issued: str | None = None
    language: str | None = None
    identifiers: tuple[str, ...] = ()
    signals: tuple[Signal, ...] = ()
    errors: tuple[str, ...] = ()
    creator_tool: str | None = None
    producer: str | None = None
    created: str | None = None
    modified: str | None = None
    subject: str | None = None
    keywords: tuple[str, ...] = ()


def read_metadata(path: Path, media: MediaType) -> EmbeddedMetadata:
    reader = _READERS.get(media)
    if reader is None:
        return EmbeddedMetadata()
    found = _Found()
    reader(path, found)
    return found.freeze()


@dataclass(slots=True)
class _Found:
    title: str | None = None
    authors: list[str] = field(default_factory=list[str])
    publisher: str | None = None
    issued: str | None = None
    language: str | None = None
    identifiers: list[str] = field(default_factory=list[str])
    signals: list[Signal] = field(default_factory=list[Signal])
    errors: list[str] = field(default_factory=list[str])
    creator_tool: str | None = None
    producer: str | None = None
    created: str | None = None
    modified: str | None = None
    subject: str | None = None
    keywords: list[str] = field(default_factory=list[str])

    def fill(self, name: str, value: str | None) -> None:
        cleaned = clean_text(value)
        if cleaned and getattr(self, name) is None:
            setattr(self, name, cleaned)

    def add_authors(self, names: Iterable[str]) -> None:
        if not self.authors:
            self.authors = [cleaned for name in names if (cleaned := clean_text(name))]

    def add_keywords(self, texts: Iterable[str]) -> None:
        if not self.keywords:
            words = (clean_text(word) for text in texts for word in _KEYWORD_SEPARATORS.split(text))
            cut = (word[:_MAX_KEYWORD].rstrip() for word in words if word)
            self.keywords = list(dict.fromkeys(cut))[:_MAX_KEYWORDS]

    def signal(self, kind: str, value: str | None, source: str) -> None:
        cleaned = clean_text(value)
        if cleaned:
            self.signals.append(Signal(kind, cleaned, source))

    def failed(self, source: str, error: Exception) -> None:
        self.errors.append(f"{source}: {type(error).__name__}: {error}"[:_MAX_ERROR])

    def freeze(self) -> EmbeddedMetadata:
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        frozen: dict[str, Any] = {
            name: tuple(cast("list[Any]", value)) if isinstance(value, list) else value
            for name, value in values.items()
        }
        frozen["subject"] = self.subject[:_MAX_SUBJECT].rstrip() if self.subject else None
        return EmbeddedMetadata(**frozen)


def clean_text(value: str | None) -> str | None:
    return _WHITESPACE.sub(" ", value).strip() or None if value else None


def _pdf(path: Path, found: _Found) -> None:
    try:
        for packet in _catalog_packets(path):
            _xmp(ElementTree.fromstring(packet), found)
    except (OSError, ValueError, ParseError, DefusedXmlException) as error:
        found.failed("pdf-xmp", error)
    try:
        document = pdfium.PdfDocument(str(path))
        try:
            info = document.get_metadata_dict()
        finally:
            document.close()
    except (pdfium.PdfiumError, OSError) as error:
        found.failed("pdf-info", error)
        return
    found.fill("title", info.get("Title"))
    if author := info.get("Author"):
        found.add_authors([author])
    found.fill("creator_tool", info.get("Creator"))
    found.fill("producer", info.get("Producer"))
    found.fill("created", _iso_date(info.get("CreationDate")))
    found.fill("modified", _iso_date(info.get("ModDate")))
    found.fill("subject", info.get("Subject"))
    if keywords := info.get("Keywords"):
        found.add_keywords([keywords])


def _catalog_packets(path: Path) -> list[bytes]:
    match document_xmp(path):
        case NoXmp.ABSENT:
            return []
        case NoXmp.UNREADABLE:
            with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                return xmp_packets(mapped, _MAX_XMP_PACKETS)
        case data:
            return xmp_packets(data, 1)


def _iso_date(value: str | None) -> str | None:
    if value is None or (match := _PDF_DATE.fullmatch(value.strip())) is None:
        return value
    part = match.groupdict()
    text = "-".join(p for p in (part["year"], part["month"], part["day"]) if p)
    if part["hour"]:
        text += f"T{part['hour']}:{part['minute'] or '00'}" + (f":{part['second']}" if part["second"] else "")
        if part["utc"]:
            text += "Z"
        elif part["sign"]:
            text += f"{part['sign']}{part['zone_hours']}:{part['zone_minutes'] or '00'}"
    return text


def _xmp(root: Element, found: _Found) -> None:
    properties = _rdf_properties(root)

    def values(namespace: str, name: str) -> list[str]:
        return properties.get(f"{{{namespace}}}{name}", [])

    found.fill("title", next(iter(values(_DC, "title")), None))
    found.add_authors(values(_DC, "creator"))
    found.fill("publisher", next(iter(values(_DC, "publisher")), None))
    found.fill("issued", next(iter(values(_DC, "date")), None))
    found.fill("language", next(iter(values(_DC, "language")), None))
    found.identifiers.extend(values(_DC, "identifier"))
    found.fill("creator_tool", next(iter(values(_XMP_BASIC, "CreatorTool")), None))
    found.fill("producer", next(iter(values(_XMP_PDF, "Producer")), None))
    found.fill("created", next(iter(values(_XMP_BASIC, "CreateDate")), None))
    found.fill("modified", next(iter(values(_XMP_BASIC, "ModifyDate")), None))
    found.fill("subject", next(iter(values(_DC, "description")), None))
    found.add_keywords(values(_XMP_PDF, "Keywords"))
    for value in values(_XMP_RIGHTS, "Marked"):
        found.signal("rights_marked", value.lower(), "pdf-xmp")
    for kind, namespace, name in (
        ("tdm_reservation", _TDM, "reservation"),
        ("tdm_policy", _TDM, "policy"),
        ("license", _XMP_RIGHTS, "WebStatement"),
        ("license", _XMP_RIGHTS, "UsageTerms"),
        ("copyright", _DC, "rights"),
    ):
        for value in values(namespace, name):
            found.signal(kind, value, "pdf-xmp")


def _rdf_properties(root: Element) -> dict[str, list[str]]:
    properties: defaultdict[str, list[str]] = defaultdict(list)
    for description in root.iter(f"{{{_RDF}}}Description"):
        for name, value in description.attrib.items():
            properties[name].append(value)
        for child in description:
            items = [item.text or "" for item in child.iter(f"{{{_RDF}}}li")]
            resource = child.get(f"{{{_RDF}}}resource")
            properties[child.tag].extend([resource] if resource else items or [child.text or ""])
    return {name: [value.strip() for value in found if value.strip()] for name, found in properties.items()}


def _epub(path: Path, found: _Found) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            package = _package_document(archive)
    except (zipfile.BadZipFile, OSError, KeyError, ValueError, ParseError, DefusedXmlException) as error:
        found.failed("epub-opf", error)
        return
    metadata = package.find(f"{{{_OPF}}}metadata")
    for element in [] if metadata is None else list(metadata):
        _opf_item(element, found)


def _package_document(archive: zipfile.ZipFile) -> Element:
    container = ElementTree.fromstring(_part(archive, "META-INF/container.xml"))
    rootfile = container.find(f".//{{{_CONTAINER}}}rootfile")
    path = None if rootfile is None else rootfile.get("full-path")
    if not path:
        raise ValueError("container.xml names no package document")
    return ElementTree.fromstring(_part(archive, path))


def _part(archive: zipfile.ZipFile, name: str) -> bytes:
    size = archive.getinfo(name).file_size
    if size > MAX_PART_BYTES:
        raise ValueError(f"{name} is {size} bytes, larger than the {MAX_PART_BYTES}-byte limit for metadata")
    with archive.open(name) as stream:
        return stream.read(MAX_PART_BYTES + 1)[:MAX_PART_BYTES]


_OPF_FIELDS = {
    f"{{{_DC}}}title": "title",
    f"{{{_DC}}}publisher": "publisher",
    f"{{{_DC}}}date": "issued",
    f"{{{_DC}}}language": "language",
}
_TDM_PROPERTIES = frozenset({"tdm:reservation", "tdm:policy"})


def _opf_item(element: Element, found: _Found) -> None:
    tag, text = element.tag, clean_text(element.text)
    if tag in _OPF_FIELDS:
        found.fill(_OPF_FIELDS[tag], text)
    elif tag == f"{{{_DC}}}creator" and text:
        found.authors.append(text)
    elif tag == f"{{{_DC}}}identifier" and text:
        found.identifiers.append(text)
    elif tag == f"{{{_DC}}}rights":
        found.signal("copyright", text, "epub-opf")
    elif tag == f"{{{_OPF}}}meta":
        name = element.get("property") or element.get("name")
        if name in _TDM_PROPERTIES:
            value = text if element.get("property") else element.get("content")
            found.signal(name.replace(":", "_"), value, "epub-opf")


def _core_properties(member: str, source: str, path: Path, found: _Found) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            root = ElementTree.fromstring(_part(archive, member))
    except KeyError:
        return
    except (zipfile.BadZipFile, OSError, ValueError, ParseError, DefusedXmlException) as error:
        found.failed(source, error)
        return
    first: dict[str, str | None] = {}
    for element in root.iter():
        first.setdefault(element.tag, element.text)
    found.fill("title", first.get(f"{{{_DC}}}title"))
    creator = first.get(f"{{{_DC}}}creator") or first.get(f"{{{_ODF_META}}}initial-creator")
    if creator:
        found.add_authors([creator])
    found.fill("language", first.get(f"{{{_DC}}}language"))


class HeadParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.language: str | None = None
        self.title: list[str] = []
        self.metas: list[dict[str, str]] = []
        self.links: list[dict[str, str]] = []
        self._in_title = False
        self._titled = False
        self._svg = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name.lower(): value or "" for name, value in attrs}
        if tag == "html":
            self.language = attributes.get("lang") or self.language
        elif tag == "title" and not (self._titled or self._svg):
            self._in_title = self._titled = True
        elif tag == "svg":
            self._svg += 1
        elif tag == "meta":
            self.metas.append(attributes)
        elif tag == "link":
            self.links.append(attributes)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "svg" and self._svg:
            self._svg -= 1

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title.append(data)


def _html(path: Path, found: _Found) -> None:
    parser = HeadParser()
    try:
        with path.open("rb") as stream:
            parser.feed(stream.read(_HTML_HEAD_BYTES).decode("utf-8", errors="replace"))
        parser.close()
    except (OSError, AssertionError) as error:
        found.failed("html-meta", error)
        return
    found.fill("title", "".join(parser.title))
    found.fill("language", parser.language)
    authors: list[str] = []
    for meta in parser.metas:
        name, content = meta.get("name", "").lower(), meta.get("content")
        if name in {"author", "dc.creator", "citation_author"} and content:
            authors.append(content)
        elif name in {"dc.title", "citation_title"}:
            found.fill("title", content)
        elif name in {"tdm-reservation", "tdm-policy"}:
            found.signal(name.replace("-", "_"), content, "html-meta")
        elif name == "robots" and content and re.search(r"\bnoai\b|\bnoimageai\b", content.lower()):
            found.signal("robots", content, "html-meta")
        elif name in {"dc.rights", "dcterms.rights"}:
            found.signal("copyright", content, "html-meta")
    found.add_authors(authors)
    for link in parser.links:
        if "license" in link.get("rel", "").lower().split():
            found.signal("license", link.get("href"), "html-meta")


def _exif(path: Path, found: _Found) -> None:
    try:
        with open_image(path) as image:
            exif = image.getexif()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, SyntaxError, ValueError) as error:
        found.failed("exif", error)
        return
    if artist := exif.get(_EXIF_ARTIST):
        found.add_authors([str(artist)])
    if notice := exif.get(_EXIF_COPYRIGHT):
        found.signal("copyright", str(notice), "exif")


_OOXML = partial(_core_properties, "docProps/core.xml", "ooxml-core")
_ODF = partial(_core_properties, "meta.xml", "odf-meta")
_READERS: dict[MediaType, Callable[[Path, _Found], None]] = {
    MediaType.PDF: _pdf,
    MediaType.EPUB: _epub,
    **dict.fromkeys((MediaType.DOCX, MediaType.PPTX, MediaType.XLSX), _OOXML),
    **dict.fromkeys((MediaType.ODT, MediaType.ODP, MediaType.ODS), _ODF),
    MediaType.HTML: _html,
    **dict.fromkeys((MediaType.PNG, MediaType.JPEG, MediaType.TIFF, MediaType.WEBP), _exif),
}
