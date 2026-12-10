import codecs
import io
import posixpath
import re
import zipfile
from dataclasses import dataclass, replace
from enum import Enum, auto
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

from defusedxml import ElementTree
from docling.utils.image_utils import RASTER_IMAGE_FORMATS
from PIL import Image, ImageOps

from chaos_to_model.adapters.figure_images import Crop, ImageFormat, crop_of
from chaos_to_model.core.errors import InvalidOutputError

_CONTAINER = "META-INF/container.xml"
_CONTAINER_NS = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
_OPF_NS = {"opf": "http://www.idpf.org/2007/opf"}
_BODY = re.compile(r"<body[^>]*>(.*?)</body>", re.DOTALL | re.IGNORECASE)
_HIDDEN_STYLE = re.compile(r"display:none|visibility:(?:hidden|collapse)|opacity:0(?:;|$)")
_TRUE = frozenset({"true", "1", "yes"})
_VOID = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_IMPLIED_END = {
    "li": ({"li"}, {"ul", "ol", "menu"}),
    "dt": ({"dt", "dd"}, {"dl"}),
    "dd": ({"dt", "dd"}, {"dl"}),
    "td": ({"td", "th"}, {"tr", "table"}),
    "th": ({"td", "th"}, {"tr", "table"}),
    "tr": ({"tr", "td", "th"}, {"table", "thead", "tbody", "tfoot"}),
}
_NOT_A_MEMBER = ("data:", "http://", "https://", "/")
_MAX_BYTES = 64 << 20
_WHITESPACE = re.compile(r"\s+")


class _Seen(Enum):
    SHOWN = auto()
    LISTED = auto()
    UNSEEN = auto()


@dataclass(frozen=True, slots=True)
class EpubImage:
    member: str
    alt: str
    caption: str


def epub_images(path: Path) -> list[EpubImage]:
    try:
        with zipfile.ZipFile(path) as archive:
            found: list[EpubImage] = []
            for document in _spine(archive):
                try:
                    text = _decoded(_read(archive, document))
                except (KeyError, UnicodeDecodeError):
                    continue
                parser = _Images(posixpath.dirname(document))
                body = _BODY.search(text)
                parser.feed(body.group(1) if body else text)
                parser.close()
                found.extend(parser.found)
            return found
    except (zipfile.BadZipFile, OSError, ElementTree.ParseError, KeyError) as error:
        raise InvalidOutputError(f"{path.name} is not an EPUB whose spine can be read: {error}") from None


@dataclass(frozen=True, slots=True)
class EpubAsset:
    crop: Crop
    raw_bytes: bytes
    raw_mime: str


def epub_extract(path: Path, member: str, *, max_side: int, fmt: ImageFormat = "png") -> EpubAsset:
    try:
        with zipfile.ZipFile(path) as archive:
            data = _read(archive, member)
    except KeyError:
        raise InvalidOutputError(f"the EPUB holds no image {member!r}") from None
    except (zipfile.BadZipFile, OSError) as error:
        raise InvalidOutputError(f"the EPUB's image {member!r} cannot be read: {error}") from None
    try:
        with Image.open(io.BytesIO(data), formats=RASTER_IMAGE_FORMATS) as image:
            raw_mime = Image.MIME.get(image.format or "", "application/octet-stream")
            cropped = crop_of(ImageOps.exif_transpose(image), max_side, fmt=fmt)
            return EpubAsset(crop=cropped, raw_bytes=data, raw_mime=raw_mime)
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise InvalidOutputError(f"the EPUB's {member!r} is not an image Pillow reads: {error}") from None


def epub_crop(path: Path, member: str, *, max_side: int, fmt: ImageFormat = "png") -> Crop:
    return epub_extract(path, member, max_side=max_side, fmt=fmt).crop


def _spine(archive: zipfile.ZipFile) -> list[str]:
    rootfile = ElementTree.fromstring(_read(archive, _CONTAINER)).find(".//c:rootfile", _CONTAINER_NS)
    package = rootfile.get("full-path") if rootfile is not None else None
    if not package:
        raise KeyError(f"{_CONTAINER} names no package document")
    opf = ElementTree.fromstring(_read(archive, package))
    folder = posixpath.dirname(package)
    hrefs = {
        item.get("id"): unquote(item.get("href") or "")
        for item in opf.findall(".//opf:manifest/opf:item", _OPF_NS)
    }
    return [
        posixpath.normpath(posixpath.join(folder, hrefs[ref]))
        for itemref in opf.findall(".//opf:spine/opf:itemref", _OPF_NS)
        if (ref := itemref.get("idref")) in hrefs and hrefs[ref]
    ]


def _read(archive: zipfile.ZipFile, member: str) -> bytes:
    info = archive.getinfo(member)
    if info.file_size > _MAX_BYTES:
        raise OSError(f"{member} holds {info.file_size} bytes, more than the {_MAX_BYTES} read")
    return archive.read(info)


def _decoded(document: bytes) -> str:
    if document.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return document.decode("utf-16")
    return document.decode("utf-8")


def _hidden(attrs: list[tuple[str, str | None]]) -> bool:
    values = dict(attrs)
    return (
        "hidden" in values
        or (values.get("aria-hidden") or "").strip().lower() in _TRUE
        or bool(_HIDDEN_STYLE.search(_WHITESPACE.sub("", (values.get("style") or "").lower())))
    )


class _Images(HTMLParser):
    def __init__(self, folder: str) -> None:
        super().__init__(convert_charrefs=True)
        self._folder = folder
        self.found: list[EpubImage] = []
        self._open: list[tuple[str, _Seen]] = []
        self._figures: list[tuple[list[int], list[str]]] = []
        self._captions = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._close_implied(tag)
        seen = self._seen(tag, attrs)
        if tag == "img" and seen is _Seen.SHOWN:
            self._image(attrs)
        if tag in _VOID:
            return
        self._open.append((tag, seen))
        if tag == "figure":
            self._figures.append(([], []))
        elif tag == "figcaption" and self._figures:
            self._captions += 1

    def _close_implied(self, tag: str) -> None:
        if tag not in _IMPLIED_END:
            return
        closes, stops = _IMPLIED_END[tag]
        while nearest := next((name for name, _ in reversed(self._open) if name in closes | stops), None):
            if nearest in stops:
                return
            self.handle_endtag(nearest)

    def _seen(self, tag: str, attrs: list[tuple[str, str | None]]) -> _Seen:
        around = self._open[-1][1] if self._open else _Seen.SHOWN
        if around is _Seen.UNSEEN or _hidden(attrs):
            return _Seen.UNSEEN
        if around is _Seen.LISTED:
            return {"dd": _Seen.SHOWN, "div": _Seen.LISTED}.get(tag, _Seen.UNSEEN)
        return _Seen.LISTED if tag == "dl" else _Seen.SHOWN

    def handle_endtag(self, tag: str) -> None:
        if tag not in {name for name, _ in self._open}:
            return
        while self._open:
            name, _ = self._open.pop()
            if name == "figcaption" and self._captions:
                self._captions -= 1
            if name == "figure" and self._figures:
                images, caption = self._figures.pop()
                text = _WHITESPACE.sub(" ", "".join(caption)).strip()
                for index in images:
                    self.found[index] = replace(self.found[index], caption=text)
            if name == tag:
                return

    def handle_data(self, data: str) -> None:
        if self._captions and self._figures:
            self._figures[-1][1].append(data)

    def _image(self, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        source = values.get("src") or ""
        member = (
            source
            if not source or source.startswith(_NOT_A_MEMBER)
            else posixpath.normpath(posixpath.join(self._folder, unquote(source)))
        )
        if self._figures:
            self._figures[-1][0].append(len(self.found))
        self.found.append(EpubImage(member=member, alt=(values.get("alt") or "").strip(), caption=""))
