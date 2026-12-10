import io
import posixpath
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from chaos_to_model.adapters.figure_images import hamming64, phash64

_MAX_BYTES = 64 << 20
_MEDIA_PREFIXES = ("word/media/", "ppt/media/", "xl/media/", "pictures/")
_MAX_PHASH_DISTANCE = 4
_MAX_ASPECT_DRIFT = 0.1
_EXT_MIME: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


@dataclass(frozen=True, slots=True)
class OfficeMedia:
    member: str
    raw_bytes: bytes
    mime_type: str
    size: tuple[int, int] | None
    phashes: tuple[str, ...]


def office_media(path: Path) -> tuple[OfficeMedia, ...]:
    """Read raw embedded media members from an OOXML or ODF archive before any re-encoding."""
    try:
        with zipfile.ZipFile(path) as archive:
            found: list[OfficeMedia] = []
            for info in sorted(archive.infolist(), key=lambda item: item.filename):
                if info.is_dir() or info.file_size > _MAX_BYTES:
                    continue
                norm = posixpath.normpath(info.filename).lstrip("/")
                if not norm.lower().startswith(_MEDIA_PREFIXES):
                    continue
                data = archive.read(info)
                mime = _sniff_mime(data, norm)
                size, phashes, pil_mime = _probe_image(data)
                if mime == "application/octet-stream" and pil_mime is not None:
                    mime = pil_mime
                found.append(
                    OfficeMedia(
                        member=norm,
                        raw_bytes=data,
                        mime_type=mime,
                        size=size,
                        phashes=phashes,
                    )
                )
            return tuple(found)
    except (zipfile.BadZipFile, OSError):
        return ()


def match_office_media(
    embedded_bytes: bytes,
    crop_phash: str,
    crop_size: tuple[int, int],
    pool: Sequence[OfficeMedia],
    used: set[str],
) -> OfficeMedia | None:
    """Match a Docling-extracted Office picture back to its raw archive media member."""
    exact = [item for item in pool if item.raw_bytes == embedded_bytes]
    if exact:
        return min(exact, key=lambda item: item.member in used)
    best: tuple[int, bool, int, OfficeMedia] | None = None
    for index, item in enumerate(pool):
        if not item.phashes or not _compatible_aspect(item.size, crop_size):
            continue
        dist = min(hamming64(candidate, crop_phash) for candidate in item.phashes)
        if dist > _MAX_PHASH_DISTANCE:
            continue
        key = (dist, item.member in used, index, item)
        if best is None or key[:3] < best[:3]:
            best = key
    return None if best is None else best[3]


def _probe_image(data: bytes) -> tuple[tuple[int, int] | None, tuple[str, ...], str | None]:
    try:
        with Image.open(io.BytesIO(data)) as image:
            pil_mime = Image.MIME.get(image.format or "")
            transposed = ImageOps.exif_transpose(image)
            h_transposed = phash64(transposed)
            h_raw = phash64(image)
            phashes = (h_transposed,) if h_raw == h_transposed else (h_transposed, h_raw)
            return transposed.size, phashes, pil_mime
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return None, (), None


def _sniff_mime(data: bytes, member: str) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return _EXT_MIME.get(Path(member).suffix.lower(), "application/octet-stream")


def _compatible_aspect(media_size: tuple[int, int] | None, crop_size: tuple[int, int]) -> bool:
    if media_size is None or min(media_size) <= 0 or min(crop_size) <= 0:
        return True
    mw, mh = media_size
    cw, ch = crop_size
    crop_ratio = cw / ch
    direct = mw / mh
    swapped = mh / mw
    return (
        abs(direct - crop_ratio) / max(direct, crop_ratio) <= _MAX_ASPECT_DRIFT
        or abs(swapped - crop_ratio) / max(swapped, crop_ratio) <= _MAX_ASPECT_DRIFT
    )
