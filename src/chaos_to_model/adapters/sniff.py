import zipfile
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from xml.etree.ElementTree import ParseError

from defusedxml import DefusedXmlException, ElementTree
from PIL import Image, UnidentifiedImageError

from chaos_to_model.adapters.images import open_image
from chaos_to_model.adapters.pdfium import PdfCorruptError, PdfEncryptedError, probe_pdf
from chaos_to_model.config import IngestConfig
from chaos_to_model.core.errors import SourceVanishedError
from chaos_to_model.core.model import Frozen

if TYPE_CHECKING:
    from docling.backend.utils.archive_limits import ArchiveLimits

_HEAD_BYTES = 8192
_MAX_UTF8_CONTINUATION = 3
_PDF_MAGIC_WINDOW = 1024
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"
_OOXML_SUFFIXES = {".docx", ".xlsx", ".pptx"}
_FONT_OBFUSCATION = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}
_OPEN_DOCUMENT = {
    "application/vnd.oasis.opendocument.text": "odt",
    "application/vnd.oasis.opendocument.presentation": "odp",
    "application/vnd.oasis.opendocument.spreadsheet": "ods",
}
_OOXML_PARTS = {"word/": "docx", "ppt/": "pptx", "xl/": "xlsx"}


class MediaType(StrEnum):
    PDF = "pdf"
    EPUB = "epub"
    DOCX = "docx"
    PPTX = "pptx"
    XLSX = "xlsx"
    ODT = "odt"
    ODP = "odp"
    ODS = "ods"
    HTML = "html"
    MARKDOWN = "markdown"
    TEXT = "text"
    LATEX = "latex"
    PNG = "png"
    JPEG = "jpeg"
    TIFF = "tiff"
    WEBP = "webp"
    UNKNOWN = "unknown"

    @property
    def paginated(self) -> bool:
        return self in {MediaType.PDF, MediaType.PNG, MediaType.JPEG, MediaType.TIFF, MediaType.WEBP}

    @property
    def image(self) -> bool:
        return self.paginated and self is not MediaType.PDF


if TYPE_CHECKING:
    ARCHIVE_LIMITS: dict[MediaType, ArchiveLimits]


class QuarantineReason(StrEnum):
    EMPTY = "empty"
    TOO_LARGE = "too_large"
    UNSUPPORTED_FORMAT = "unsupported_format"
    ENCRYPTED = "encrypted"
    DRM = "drm"
    CORRUPT = "corrupt"


@dataclass(frozen=True, slots=True)
class TriageVerdict:
    verdict: Literal["accepted", "quarantined"]
    reason: QuarantineReason | None = None
    detail: str | None = None
    page_count: int | None = None
    pdf_permissions: int | None = None


def _quarantine(reason: QuarantineReason, detail: str) -> TriageVerdict:
    return TriageVerdict("quarantined", reason, detail)


class Inspection(Frozen):
    media: MediaType
    verdict: TriageVerdict


def inspect_file(path: Path, size: int, config: IngestConfig) -> Inspection:
    try:
        media = sniff(path)
        return Inspection(media=media, verdict=triage(path, media, size, config))
    except FileNotFoundError as error:
        raise SourceVanishedError(f"{path} disappeared while it was being inspected") from error


def sniff(path: Path) -> MediaType:
    with path.open("rb") as stream:
        head = stream.read(_HEAD_BYTES)
    if b"%PDF-" in head[:_PDF_MAGIC_WINDOW]:
        return MediaType.PDF
    if head.startswith(_ZIP_MAGIC):
        return _sniff_zip(path)
    return _sniff_image(head) or _sniff_text(path.suffix.lower(), head)


def _sniff_zip(path: Path) -> MediaType:
    with suppress(zipfile.BadZipFile, OSError), zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if "mimetype" in names:
            declared = archive.read("mimetype").decode("ascii", errors="replace").strip()
            if declared == "application/epub+zip":
                return MediaType.EPUB
            if declared in _OPEN_DOCUMENT:
                return MediaType(_OPEN_DOCUMENT[declared])
        if "[Content_Types].xml" in names:
            for prefix, media in _OOXML_PARTS.items():
                if any(name.startswith(prefix) for name in names):
                    return MediaType(media)
    return MediaType.UNKNOWN


def _sniff_image(head: bytes) -> MediaType | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return MediaType.PNG
    if head.startswith(b"\xff\xd8\xff"):
        return MediaType.JPEG
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return MediaType.TIFF
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return MediaType.WEBP
    return None


def _sniff_text(suffix: str, head: bytes) -> MediaType:
    text = _utf8(head)
    if text is None or "\x00" in text:
        return MediaType.UNKNOWN
    lowered = text.lstrip().lower()
    if lowered.startswith(("<!doctype html", "<html")) or (
        lowered.startswith("<?xml") and "<html" in lowered
    ):
        return MediaType.HTML
    return MediaType.LATEX if "\\documentclass" in text else _TEXT_SUFFIXES.get(suffix, MediaType.UNKNOWN)


def _utf8(head: bytes) -> str | None:
    try:
        return head.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        if len(head) < _HEAD_BYTES or error.start < len(head) - _MAX_UTF8_CONTINUATION:
            return None
        return head[: error.start].decode("utf-8-sig")


def triage(path: Path, media: MediaType, size: int, config: IngestConfig) -> TriageVerdict:
    if size == 0:
        return _quarantine(QuarantineReason.EMPTY, "the file is empty")
    if size > config.max_file_bytes:
        detail = f"{size} bytes exceeds ingest.max_file_bytes={config.max_file_bytes}"
        return _quarantine(QuarantineReason.TOO_LARGE, detail)
    if media is MediaType.UNKNOWN:
        return _triage_unknown(path, path.suffix.lower())
    check = _CHECKS.get(media)
    return check(path) if check is not None else TriageVerdict("accepted")


def _triage_pdf(path: Path) -> TriageVerdict:
    try:
        probe = probe_pdf(path)
    except PdfEncryptedError as error:
        return _quarantine(QuarantineReason.ENCRYPTED, f"password required: {error}")
    except PdfCorruptError as error:
        return _quarantine(QuarantineReason.CORRUPT, str(error))
    return TriageVerdict("accepted", page_count=probe.page_count, pdf_permissions=probe.permissions)


def _triage_epub(path: Path) -> TriageVerdict:
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if "META-INF/rights.xml" in names:
                return _quarantine(
                    QuarantineReason.DRM, "META-INF/rights.xml declares a rights-management scheme"
                )
            if "META-INF/encryption.xml" in names:
                algorithms = _encryption_algorithms(archive.read("META-INF/encryption.xml"))
                if algorithms - _FONT_OBFUSCATION:
                    return _quarantine(QuarantineReason.DRM, f"content encrypted with {sorted(algorithms)}")
            if bad := archive.testzip():
                return _quarantine(QuarantineReason.CORRUPT, f"bad CRC in {bad}")
    except (zipfile.BadZipFile, OSError, ParseError, DefusedXmlException) as error:
        return _quarantine(QuarantineReason.CORRUPT, str(error))
    return TriageVerdict("accepted")


def _encryption_algorithms(xml: bytes) -> set[str]:
    root = ElementTree.fromstring(xml)
    return {
        element.attrib["Algorithm"]
        for element in root.iter()
        if element.tag.endswith("EncryptionMethod") and "Algorithm" in element.attrib
    }


def _triage_zip(path: Path, limits: "ArchiveLimits | None" = None) -> TriageVerdict:
    verdict = TriageVerdict("accepted")
    if limits is not None:
        from docling.backend.utils.archive_limits import (  # noqa: PLC0415
            ArchiveLimitError,
            check_archive_limits,
        )

        try:
            with zipfile.ZipFile(path) as archive:
                check_archive_limits(archive, limits)
                if bad := archive.testzip():
                    verdict = _quarantine(QuarantineReason.CORRUPT, f"bad CRC in {bad}")
        except ArchiveLimitError as error:
            verdict = _quarantine(QuarantineReason.TOO_LARGE, f"over the parser's archive limits: {error}")
        except (zipfile.BadZipFile, OSError) as error:
            verdict = _quarantine(QuarantineReason.CORRUPT, str(error))
        return verdict
    try:
        with zipfile.ZipFile(path) as archive:
            if bad := archive.testzip():
                verdict = _quarantine(QuarantineReason.CORRUPT, f"bad CRC in {bad}")
    except (zipfile.BadZipFile, OSError) as error:
        verdict = _quarantine(QuarantineReason.CORRUPT, str(error))
    return verdict


def _triage_image(path: Path) -> TriageVerdict:
    try:
        with open_image(path) as image:
            frames = int(getattr(image, "n_frames", 1))
            image.verify()
        with open_image(path) as image:
            image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as error:
        return _quarantine(QuarantineReason.CORRUPT, f"undecodable image: {error}")
    return TriageVerdict("accepted", page_count=frames)


def _triage_unknown(path: Path, suffix: str) -> TriageVerdict:
    with path.open("rb") as stream:
        head = stream.read(len(_OLE_MAGIC))
    if head.startswith(_ZIP_MAGIC):
        try:
            zipfile.ZipFile(path).close()
        except (zipfile.BadZipFile, OSError) as error:
            return _quarantine(QuarantineReason.CORRUPT, f"unreadable ZIP container: {error}")
        return _quarantine(
            QuarantineReason.UNSUPPORTED_FORMAT, "a ZIP container of no supported document type"
        )
    if head == _OLE_MAGIC:
        if suffix in _OOXML_SUFFIXES:
            return _quarantine(
                QuarantineReason.ENCRYPTED, "an OLE container named as Office Open XML is encrypted"
            )
        return _quarantine(
            QuarantineReason.UNSUPPORTED_FORMAT, "legacy binary Office formats are not supported"
        )
    return _quarantine(QuarantineReason.UNSUPPORTED_FORMAT, "no supported document type recognized")


_TEXT_SUFFIXES = {".md": MediaType.MARKDOWN, ".markdown": MediaType.MARKDOWN, ".txt": MediaType.TEXT}


@cache
def _archive_limits() -> "dict[MediaType, ArchiveLimits]":
    from docling.backend.utils.archive_limits import ArchiveLimits  # noqa: PLC0415
    from docling.datamodel.backend_options import (  # noqa: PLC0415
        MsExcelBackendOptions,
        MsPowerpointBackendOptions,
        MsWordBackendOptions,
    )

    return {
        MediaType.DOCX: ArchiveLimits.from_options(MsWordBackendOptions.model_validate({})),
        MediaType.PPTX: ArchiveLimits.from_options(MsPowerpointBackendOptions.model_validate({})),
        MediaType.XLSX: ArchiveLimits.from_options(MsExcelBackendOptions.model_validate({})),
    }


def _triage_ooxml(media: MediaType) -> Callable[[Path], TriageVerdict]:
    def check(path: Path) -> TriageVerdict:
        return _triage_zip(path, limits=_archive_limits()[media])

    return check


_CHECKS: dict[MediaType, Callable[[Path], TriageVerdict]] = {
    MediaType.PDF: _triage_pdf,
    MediaType.EPUB: _triage_epub,
    MediaType.DOCX: _triage_ooxml(MediaType.DOCX),
    MediaType.PPTX: _triage_ooxml(MediaType.PPTX),
    MediaType.XLSX: _triage_ooxml(MediaType.XLSX),
    **dict.fromkeys((MediaType.ODT, MediaType.ODP, MediaType.ODS), _triage_zip),
    **dict.fromkeys((MediaType.PNG, MediaType.JPEG, MediaType.TIFF, MediaType.WEBP), _triage_image),
}


def __getattr__(name: str) -> object:
    if name == "ARCHIVE_LIMITS":
        return _archive_limits()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
