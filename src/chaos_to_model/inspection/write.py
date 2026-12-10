import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from chaos_to_model.adapters.page_image import PageImage, png_of
from chaos_to_model.core.errors import UnitError
from chaos_to_model.core.model import Frozen
from chaos_to_model.inspection.markup import Nav, Shown, ShownAsset, document_html, page_html
from chaos_to_model.inspection.views import DocumentView, PageView
from chaos_to_model.pipeline.protocol import WorkerError
from chaos_to_model.store.rows import AssetRow

type Render = Callable[[int], PageImage]
type Progress = Callable[[int, int], None]
type AssetReader = Callable[[str], bytes | None]

INDEX = "index.html"
_ASSET_EXT = {"image/png": "png", "image/webp": "webp", "image/jpeg": "jpg"}


@dataclass(frozen=True, slots=True)
class AssetAudit:
    total: int = 0
    by_role: Mapping[str, int] = field(default_factory=dict[str, int])
    verified: int = 0
    missing_in_cas: int = 0
    hash_mismatches: int = 0


@dataclass(frozen=True, slots=True)
class InspectedPage:
    view: PageView
    html: Path
    image: Path | None
    problem: str | None
    assets: AssetAudit = field(default_factory=AssetAudit)


@dataclass(frozen=True, slots=True)
class InspectedDocument:
    view: DocumentView
    html: Path
    pages: tuple[Path, ...]
    problems: dict[int, str]
    assets: AssetAudit = field(default_factory=AssetAudit)


class _Note(Frozen):
    width: int
    height: int
    page_width: float
    page_height: float
    dpi: float
    how: str


def page_file(page: int) -> str:
    return f"page-{page:04d}.html"


def write_page(  # noqa: PLR0913
    folder: Path,
    view: PageView,
    render: Render,
    *,
    dpi: float,
    nav: Nav | None = None,
    asset_bytes: AssetReader | None = None,
) -> InspectedPage:
    shown, image, problem = _image(folder, view, render, dpi=dpi)
    assets = _stage_assets(folder, view.assets, asset_bytes)
    path = folder / page_file(view.page_no)
    _write(path, page_html(view, shown, problem=problem, nav=nav, assets=assets).encode())
    return InspectedPage(view, path, image, problem, _audit_assets(view.assets, assets))


def write_document(  # noqa: PLR0913
    folder: Path,
    view: DocumentView,
    render: Render,
    *,
    dpi: float,
    on_progress: Progress | None = None,
    asset_bytes: AssetReader | None = None,
) -> InspectedDocument:
    shown: dict[int, Shown] = {}
    problems: dict[int, str] = {}
    pages: list[Path] = []
    staged: dict[str, ShownAsset] = _stage_assets(folder, view.assets, asset_bytes)
    count = len(view.pages)
    if on_progress is not None and count > 0:
        on_progress(0, count)
    for done, page in enumerate(view.pages, start=1):
        number = page.page_no
        nav = Nav(
            previous=page_file(number - 1) if number > 1 else None,
            next=page_file(number + 1) if number < count else None,
            index=INDEX,
        )
        written = write_page(folder, page, render, dpi=dpi, nav=nav, asset_bytes=asset_bytes)
        pages.append(written.html)
        if written.problem is not None:
            problems[number] = written.problem
        if (found := _shown(folder, number, dpi)) is not None:
            shown[number] = found
        if on_progress is not None:
            on_progress(done, count)
    links = {page.page_no: page_file(page.page_no) for page in view.pages}
    path = folder / INDEX
    _write(path, document_html(view, shown, links, assets=staged).encode())
    return InspectedDocument(view, path, tuple(pages), problems, _audit_assets(view.assets, staged))


def _audit_assets(rows: Iterable[AssetRow], staged: Mapping[str, ShownAsset]) -> AssetAudit:
    unique: dict[str, AssetRow] = {}
    for asset in rows:
        unique.setdefault(asset.asset_sha256, asset)
    if not unique:
        return AssetAudit()
    by_role = dict(sorted(Counter(asset.role.value for asset in unique.values()).items()))
    if not staged:
        return AssetAudit(total=len(unique), by_role=by_role)
    verified = missing = mismatches = 0
    for sha in unique:
        shown = staged.get(sha)
        if shown is None:
            continue
        if shown.href is None:
            missing += 1
        elif shown.hash_ok:
            verified += 1
        else:
            mismatches += 1
    return AssetAudit(
        total=len(unique),
        by_role=by_role,
        verified=verified,
        missing_in_cas=missing,
        hash_mismatches=mismatches,
    )


def _stage_assets(
    folder: Path, assets: Iterable[AssetRow], asset_bytes: AssetReader | None
) -> dict[str, ShownAsset]:
    if asset_bytes is None:
        return {}
    staged: dict[str, ShownAsset] = {}
    for asset in assets:
        sha = asset.asset_sha256
        if sha in staged:
            continue
        ext = _ASSET_EXT.get(asset.mime_type, "png")
        target = folder / "assets" / f"{sha}.{ext}"
        raw = target.read_bytes() if target.is_file() else asset_bytes(sha)
        if raw is None:
            staged[sha] = ShownAsset(href=None, hash_ok=False)
            continue
        hash_ok = hashlib.sha256(raw).hexdigest() == sha
        if not target.is_file():
            _write(target, raw)
        staged[sha] = ShownAsset(href=f"assets/{target.name}", hash_ok=hash_ok)
    return staged


def _image(
    folder: Path, view: PageView, render: Render, *, dpi: float
) -> tuple[Shown | None, Path | None, str | None]:
    found = _shown(folder, view.page_no, dpi)
    png, note = _paths(folder, view.page_no, dpi)
    if found is not None:
        return found, png, None
    try:
        image = render(view.page_no)
    except (UnitError, WorkerError, ValueError) as error:
        return None, None, str(error)
    _write(png, png_of(image))
    record = _Note(
        width=image.width,
        height=image.height,
        page_width=image.page_width,
        page_height=image.page_height,
        dpi=image.dpi,
        how=_how(view.media_type, image, dpi),
    )
    _write(note, record.model_dump_json().encode())
    return _shown_of(png, record), png, None


def _shown(folder: Path, page: int, dpi: float) -> Shown | None:
    png, note = _paths(folder, page, dpi)
    if not (png.is_file() and note.is_file()):
        return None
    try:
        record = _Note.model_validate(json.loads(note.read_text(encoding="utf-8")))
    except (ValueError, ValidationError):
        return None
    return _shown_of(png, record)


def _shown_of(png: Path, record: _Note) -> Shown:
    return Shown(
        href=f"{png.parent.name}/{png.name}",
        page_width=record.page_width,
        page_height=record.page_height,
        how=record.how,
    )


def _paths(folder: Path, page: int, dpi: float) -> tuple[Path, Path]:
    stem = f"{page:04d}@{dpi:g}dpi"
    return folder / "pages" / f"{stem}.png", folder / "pages" / f"{stem}.json"


def _how(media: str, image: PageImage, dpi: float) -> str:
    if media != "pdf":
        return f"the image's own pixels, at {image.dpi:.0f} dpi"
    lowered = (
        f", lowered from {dpi:g} to fit {max(image.width, image.height)} pixels"
        if image.dpi < dpi - 0.5
        else ""
    )
    return f"rendered by pdfium at {image.dpi:.0f} dpi{lowered}"


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_bytes(data)
    partial.replace(path)
