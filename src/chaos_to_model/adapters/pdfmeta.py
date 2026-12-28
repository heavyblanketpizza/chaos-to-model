import base64
import io
import logging
import mmap
import re
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import count
from pathlib import Path
from xml.etree.ElementTree import Element, ParseError, SubElement
from xml.sax.saxutils import XMLGenerator
from xml.sax.xmlreader import AttributesNSImpl

import pypdfium2 as pdfium
from defusedxml import DefusedXmlException, ElementTree
from pypdf import PdfReader
from pypdf.errors import PyPdfError
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NumberObject,
    PdfObject,
    StreamObject,
    TextStringObject,
)

from chaos_to_model.core.model import Frozen

logging.getLogger("pypdf").setLevel(logging.ERROR)

_PACKET_START, _PACKET_END = b"<x:xmpmeta", b"</x:xmpmeta>"
_PACKET_ID = "W5M0MpCehiHzreSzNTczkc9d"
_MAX_ERROR = 300
_TAIL = 2048
_STARTXREF = re.compile(rb"startxref\s+(\d+)")
_OBJECT = re.compile(rb"\d+\s+\d+\s+obj\b")
_XREF_TYPE = re.compile(rb"/Type\s*/XRef\b")
_MAX_TABLE_OFFSET = 10**10 - 1

_X = "adobe:ns:meta/"
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_DC = "http://purl.org/dc/elements/1.1/"
_XML = "http://www.w3.org/XML/1998/namespace"
_PREFIXES = (("x", _X), ("rdf", _RDF), ("dc", _DC))
_DESCRIPTION, _ABOUT, _LI = f"{{{_RDF}}}Description", f"{{{_RDF}}}about", f"{{{_RDF}}}li"
_LANG = f"{{{_XML}}}lang"
_PDFA_PART = "{http://www.aiim.org/pdfa/ns/id/}part"
_FIELDS = ("title", "creator", "contributor", "publisher", "date", "language")
_FIELD_TAGS = frozenset(f"{{{_DC}}}{name}" for name in _FIELDS)
_NOT_XML = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


class NoXmp(Enum):
    ABSENT = "the file is readable and its catalog names no metadata stream"
    UNREADABLE = "pypdf could not read the file, or the stream it names holds no XMP packet"


@dataclass(frozen=True, slots=True)
class PdfMetadata:
    title: str | None
    authors: tuple[str, ...]
    contributors: tuple[str, ...]
    publisher: str | None
    issued: str | None
    language: str | None

    @property
    def author(self) -> str | None:
        return "; ".join(filter(None, self.authors)) or "; ".join(filter(None, self.contributors)) or None


class Update(Frozen):
    appended: str | None
    refused: str | None
    replaced_xmp: bool


@dataclass(frozen=True, slots=True)
class Readback:
    pages: int
    title: str | None
    author: str | None
    xmp_title: str | None


class PdfWriteError(Exception): ...


def xmp_packets(data: bytes | mmap.mmap, limit: int) -> list[bytes]:
    packets: list[bytes] = []
    position = 0
    while len(packets) < limit:
        start = data.find(_PACKET_START, position)
        end = data.find(_PACKET_END, start) if start >= 0 else -1
        if end < 0:
            break
        position = end + len(_PACKET_END)
        packets.append(data[start:position])
    return packets


def document_xmp(path: Path) -> bytes | NoXmp:
    try:
        with path.open("rb") as stream:
            metadata = PdfReader(stream, strict=False).root_object.get("/Metadata")
            if metadata is None:
                return NoXmp.ABSENT
            document = metadata.get_object()
            data = document.get_data() if isinstance(document, StreamObject) else b""
    except (OSError, PyPdfError, ValueError, KeyError, TypeError, NotImplementedError):
        return NoXmp.UNREADABLE
    return data if xmp_packets(data, 1) else NoXmp.UNREADABLE


def _is_pdfa(xmp: bytes) -> bool:
    packet = _parse_packet(xmp)
    if packet is None:
        return b"pdfaid:part" in xmp
    return any(_PDFA_PART in element.attrib or element.tag == _PDFA_PART for element in packet.root.iter())


@dataclass(frozen=True, slots=True)
class _Packet:
    root: Element
    rdf: Element
    prefixes: tuple[tuple[str, str], ...]


def _merge_xmp(packet: _Packet | None, metadata: PdfMetadata) -> bytes:
    fields = _dc_fields(metadata)
    packet = packet or _fresh_packet()
    descriptions = [child for child in packet.rdf if child.tag == _DESCRIPTION]
    for description in descriptions:
        for child in [child for child in description if child.tag in _FIELD_TAGS]:
            description.remove(child)
        for name in [name for name in description.attrib if name in _FIELD_TAGS]:
            del description.attrib[name]
    target = descriptions[0] if descriptions else SubElement(packet.rdf, _DESCRIPTION, {_ABOUT: ""})
    for name, container, values in fields:
        if values:
            items = SubElement(SubElement(target, f"{{{_DC}}}{name}"), f"{{{_RDF}}}{container}")
            for value in values:
                SubElement(items, _LI, {_LANG: "x-default"} if name == "title" else {}).text = value
    merged = _serialize(packet)
    if _parse_packet(merged) is None:
        raise PdfWriteError("the merged XMP packet does not parse")
    return merged


def _dc_fields(metadata: PdfMetadata) -> list[tuple[str, str, tuple[str, ...]]]:
    fields: list[tuple[str, str, tuple[str, ...]]] = []
    for name, container, values in (
        ("title", "Alt", (metadata.title,)),
        ("creator", "Seq", metadata.authors),
        ("contributor", "Bag", metadata.contributors),
        ("publisher", "Bag", (metadata.publisher,)),
        ("date", "Seq", (metadata.issued,)),
        ("language", "Bag", (metadata.language,)),
    ):
        present = tuple(value for value in values if value)
        for value in present:
            if (char := _NOT_XML.search(value)) is not None:
                raise ValueError(f"U+{ord(char[0]):04X} in dc:{name} is a character XML does not allow")
        fields.append((name, container, present))
    return fields


def _parse_packet(data: bytes) -> _Packet | None:
    found = xmp_packets(data, 1)
    if not found:
        return None
    root: Element | None = None
    prefixes: list[tuple[str, str]] = []
    try:
        for event, item in ElementTree.iterparse(io.BytesIO(found[0]), events=("start-ns", "start")):
            if event == "start-ns":
                prefixes.append(item)
            elif root is None:
                root = item
    except (ParseError, DefusedXmlException):
        return None
    rdf = None if root is None else root.find(f"{{{_RDF}}}RDF")
    return None if root is None or rdf is None else _Packet(root, rdf, tuple(prefixes))


def _fresh_packet() -> _Packet:
    root = Element(f"{{{_X}}}xmpmeta")
    return _Packet(root, SubElement(root, f"{{{_RDF}}}RDF"), ())


def _serialize(packet: _Packet) -> bytes:
    out = io.StringIO()
    writer = XMLGenerator(out, short_empty_elements=True)
    for uri, prefix in _prefix_map(packet).items():
        writer.startPrefixMapping(prefix, uri)
    _write(writer, packet.root)
    return f'<?xpacket begin="\ufeff" id="{_PACKET_ID}"?>{out.getvalue()}<?xpacket end="w"?>'.encode()


def _prefix_map(packet: _Packet) -> dict[str, str]:
    used = {
        uri
        for element in packet.root.iter()
        for name in (element.tag, *element.attrib)
        if (uri := _split(name)[0]) is not None and uri != _XML
    }
    chosen: dict[str, str] = {}
    for prefix, uri in (*_PREFIXES, *packet.prefixes):
        if prefix and uri in used and uri not in chosen and prefix not in chosen.values():
            chosen[uri] = prefix
    spare = (f"ns{number}" for number in count() if f"ns{number}" not in chosen.values())
    for uri in sorted(used - chosen.keys()):
        chosen[uri] = next(spare)
    return chosen


def _write(writer: XMLGenerator, element: Element) -> None:
    name = _split(element.tag)
    writer.startElementNS(
        name, None, AttributesNSImpl({_split(key): value for key, value in element.attrib.items()}, {})
    )
    writer.characters(element.text or "")
    for child in element:
        _write(writer, child)
        writer.characters(child.tail or "")
    writer.endElementNS(name, None)


def _split(name: str) -> tuple[str | None, str]:
    if name.startswith("{"):
        uri, local = name[1:].split("}", 1)
        return uri, local
    return None, name


def plan_update(original: Path, metadata: PdfMetadata) -> Update:
    try:
        appended, replaced = _update(original.read_bytes(), metadata)
    except PdfWriteError as error:
        return Update(appended=None, refused=str(error), replaced_xmp=False)
    return Update(appended=base64.b64encode(appended).decode(), refused=None, replaced_xmp=replaced)


def incremental_update(original: bytes, metadata: PdfMetadata) -> bytes:
    return _update(original, metadata)[0]


def _update(original: bytes, metadata: PdfMetadata) -> tuple[bytes, bool]:
    try:
        return _increment(original, metadata)
    except PdfWriteError:
        raise
    except Exception as error:
        raise PdfWriteError(f"{type(error).__name__}: {error}"[:_MAX_ERROR]) from error


def _increment(original: bytes, metadata: PdfMetadata) -> tuple[bytes, bool]:
    previous, classic = _last_section(original)
    reader = PdfReader(io.BytesIO(original), strict=False)
    trailer = reader.trailer
    if "/Encrypt" in trailer:
        raise PdfWriteError("encrypted")
    root = trailer.get("/Root")
    catalog = root.get_object() if isinstance(root, IndirectObject) else None
    if not isinstance(root, IndirectObject) or not isinstance(catalog, DictionaryObject):
        raise PdfWriteError("the trailer names no catalog dictionary")
    form = _resolved(catalog.get("/AcroForm"))
    flags = _resolved(form.get("/SigFlags")) if isinstance(form, DictionaryObject) else None
    if "/Perms" in catalog or (isinstance(flags, int) and flags & 1):
        raise PdfWriteError("signed")
    existing = _catalog_xmp(catalog)
    if existing is not None and _is_pdfa(existing):
        raise PdfWriteError("PDF/A")
    packet = None if existing is None else _parse_packet(existing)
    old_info = trailer.get("/Info")
    kept = _info_entries(old_info, root)
    if not all(name.isascii() for value in (catalog, kept) if value is not None for name in _names(value)):
        raise PdfWriteError("the catalog or Info has a non-ASCII name, which pypdf may write as other bytes")
    numbers = count(_first_free(reader, root, old_info))
    xmp = IndirectObject(next(numbers), 0, reader)
    info = (
        old_info
        if kept is not None and isinstance(old_info, IndirectObject)
        else IndirectObject(next(numbers), 0, reader)
    )
    objects: dict[int, tuple[int, PdfObject]] = {
        xmp.idnum: (0, _metadata_stream(_merge_xmp(packet, metadata))),
        info.idnum: (info.generation, _info(kept, metadata)),
        root.idnum: (root.generation, DictionaryObject({**catalog, NameObject("/Metadata"): xmp})),
    }
    body = bytearray() if original.endswith((b"\n", b"\r")) else bytearray(b"\n")
    offsets: dict[int, tuple[int, int]] = {}
    for number in sorted(objects):
        generation, value = objects[number]
        offsets[number] = (len(original) + len(body), generation)
        body += _object(number, generation, value)
    section = len(original) + len(body)
    entries: dict[NameObject, PdfObject] = {
        NameObject("/Root"): root,
        NameObject("/Info"): info,
        NameObject("/Prev"): NumberObject(previous),
        **({NameObject("/ID"): ids} if isinstance(ids := _resolved(trailer.get("/ID")), ArrayObject) else {}),
    }
    if classic:
        size = next(numbers)
        body += _table(offsets) + b"trailer\n"
        body += _serialized(DictionaryObject({NameObject("/Size"): NumberObject(size), **entries})) + b"\n"
    else:
        number = next(numbers)
        offsets[number] = (section, 0)
        body += _object(number, 0, _xref_stream(offsets, next(numbers), entries))
    return bytes(body + f"startxref\n{section}\n%%EOF\n".encode()), "/Metadata" in catalog and packet is None


def _last_section(original: bytes) -> tuple[int, bool]:
    found = list(_STARTXREF.finditer(original, max(0, len(original) - _TAIL)))
    if not found:
        raise PdfWriteError(f"no startxref in the file's last {_TAIL:,} bytes")
    offset = int(found[-1][1])
    if original.startswith(b"xref", offset):
        return offset, True
    end = original.find(b"stream", offset)
    if end > offset and _OBJECT.match(original, offset) and _XREF_TYPE.search(original, offset, end):
        return offset, False
    raise PdfWriteError(f"startxref points at byte {offset}, where no cross-reference section begins")


def _first_free(reader: PdfReader, *references: object) -> int:
    size = reader.trailer.get("/Size")
    used = [*reader.xref_objStm, *(number for table in reader.xref.values() for number in table)]
    named = [reference.idnum for reference in references if isinstance(reference, IndirectObject)]
    return max([size if isinstance(size, int) else 0, *(number + 1 for number in (*used, *named))])


def _info_entries(reference: object, root: IndirectObject) -> DictionaryObject | None:
    if isinstance(reference, IndirectObject) and reference.idnum == root.idnum:
        return None
    info = _resolved(reference)
    return info if isinstance(info, DictionaryObject) and not isinstance(info, StreamObject) else None


def _names(value: PdfObject) -> Iterator[NameObject]:
    stack: list[object] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, NameObject):
            yield item
        elif isinstance(item, DictionaryObject):
            stack += [*item.keys(), *item.values()]
        elif isinstance(item, ArrayObject):
            stack += list(item)


def _resolved(value: object) -> object:
    return value.get_object() if isinstance(value, PdfObject) else value


def _catalog_xmp(catalog: DictionaryObject) -> bytes | None:
    try:
        stream = _resolved(catalog.get("/Metadata"))
        return stream.get_data() if isinstance(stream, StreamObject) else None
    except (OSError, PyPdfError, ValueError, KeyError, TypeError, NotImplementedError):
        return None


def _info(existing: DictionaryObject | None, metadata: PdfMetadata) -> DictionaryObject:
    info = DictionaryObject() if existing is None else DictionaryObject(existing)
    for key, value in (("/Title", metadata.title), ("/Author", metadata.author)):
        if value:
            info[NameObject(key)] = TextStringObject(value)
        else:
            info.pop(key, None)
    return info


def _metadata_stream(packet: bytes) -> DecodedStreamObject:
    stream = DecodedStreamObject()
    stream.set_data(packet)
    stream[NameObject("/Type")] = NameObject("/Metadata")
    stream[NameObject("/Subtype")] = NameObject("/XML")
    return stream


def _object(number: int, generation: int, value: PdfObject) -> bytes:
    return f"{number} {generation} obj\n".encode() + _serialized(value) + b"\nendobj\n"


def _serialized(value: PdfObject) -> bytes:
    out = io.BytesIO()
    value.write_to_stream(out)
    return out.getvalue()


def _runs(numbers: Iterable[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for number in sorted(numbers):
        if runs and sum(runs[-1]) == number:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((number, 1))
    return runs


def _table(offsets: dict[int, tuple[int, int]]) -> bytes:
    lines = [b"xref\n"]
    for first, length in _runs(offsets):
        lines.append(f"{first} {length}\n".encode())
        for number in range(first, first + length):
            offset, generation = offsets[number]
            if offset > _MAX_TABLE_OFFSET:
                raise PdfWriteError(f"offset {offset} does not fit a classic cross-reference table")
            lines.append(f"{offset:010d} {generation:05d} n \n".encode())
    return b"".join(lines)


def _xref_stream(
    offsets: dict[int, tuple[int, int]], size: int, entries: dict[NameObject, PdfObject]
) -> DecodedStreamObject:
    stream = DecodedStreamObject()
    stream.set_data(b"".join(struct.pack(">BIH", 1, *offsets[number]) for number in sorted(offsets)))
    stream.update(
        {
            NameObject("/Type"): NameObject("/XRef"),
            NameObject("/W"): ArrayObject(NumberObject(width) for width in (1, 4, 2)),
            NameObject("/Index"): ArrayObject(NumberObject(part) for run in _runs(offsets) for part in run),
            NameObject("/Size"): NumberObject(size),
            **entries,
        }
    )
    return stream


def read_back(path: Path) -> Readback:
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise PdfWriteError(f"pdfium cannot open the file: {error}"[:_MAX_ERROR]) from None
    try:
        pages, info = len(document), document.get_metadata_dict(skip_empty=True)
    finally:
        document.close()
    xmp = document_xmp(path)
    return Readback(
        pages, info.get("Title"), info.get("Author"), _xmp_title(xmp) if isinstance(xmp, bytes) else None
    )


def _xmp_title(data: bytes) -> str | None:
    packet = _parse_packet(data)
    title = None if packet is None else packet.rdf.find(f"{_DESCRIPTION}/{{{_DC}}}title")
    if title is None:
        return None
    items = title.findall(f".//{_LI}")
    item = next((item for item in items if item.get(_LANG) == "x-default"), items[0] if items else title)
    return item.text
