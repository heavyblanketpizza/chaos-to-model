"""Non-blocking live workspace telemetry and dual-protocol stage tracker for the Cassette Deck."""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import duckdb

from chaos_to_model.adapters.deck_media import DeckBox, annotate_page_png, frame_asset_png
from chaos_to_model.adapters.docling import model_cache_dirs
from chaos_to_model.adapters.page_image import PageImage, RenderedPage, page_image_of, render_page_image
from chaos_to_model.adapters.signing import key_fingerprint, public_key_path
from chaos_to_model.cli.deck.cassette_model import (
    STAGE_SPECS,
    CassetteDoc,
    CassetteLevels,
    CassetteLivePage,
    CassetteStage,
    CassetteState,
    CassetteTickerEntry,
    ReelStyle,
    TransportMode,
)
from chaos_to_model.cli.deck.live_scene import LiveDeckState, LiveStageState, rail_index_for
from chaos_to_model.config import WorkspaceConfig, load_config
from chaos_to_model.core.errors import ConfigError, UnitError, WorkspaceError
from chaos_to_model.inspection import paged
from chaos_to_model.inspection.deck import PAGED_MEDIA_TYPES, DeckSnapshot, build_deck_snapshot
from chaos_to_model.pipeline.protocol import WorkerError
from chaos_to_model.pipeline.sandbox import Sandbox
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import TABLES, ObjectRow, TableName
from chaos_to_model.store.tables import TableStore, quote
from chaos_to_model.store.views import connect
from chaos_to_model.workspace import CONFIG_FILE

if TYPE_CHECKING:
    from chaos_to_model.pipeline.events import StageEvent

type PngCacheKey = tuple[str, int, str, tuple[str, ...], int, int]
type _LiveKey = tuple[str, str, int, int]
type _StageStatus = Literal["pending", "active", "done", "failed"]
type _DocStatus = Literal["done", "active", "pending", "quarantined"]
type _TickerLevel = Literal["info", "ok", "warn", "error"]

FLIP_DURATION = 0.65
DEFAULT_POLL_INTERVAL = 1.0
MAX_TICKER_ENTRIES = 64
MAX_PNG_CACHE = 4

_SIDE_B_START_IDX = 13
_FLIP_MIDPOINT = 0.5
_FLIP_MIN_PROGRESS = 0.001
_WIND_MIN = 0.06
_WIND_MAX = 0.94
_WIND_SPAN = _WIND_MAX - _WIND_MIN
_REW_MIN_DELTA = 0.01
_REW_DT_RATE = 0.35
_PACK_R_MIN = 9.5
_PACK_R_MAX = 15.25
_PACK_SPAN_SQ = _PACK_R_MAX * _PACK_R_MAX - _PACK_R_MIN * _PACK_R_MIN
_TAPE_BASE_VEL = 36.0
_TAPE_RATE_GAIN = 4.0
_TAPE_RATE_CAP = 10.0
_INITIAL_RIGHT_PHASE = 0.45
_MODE_SPIN_DIR: Mapping[TransportMode, float] = {
    "standby": 0.0,
    "play": -1.0,
    "rec": -1.0,
    "flip": 0.0,
    "rew": 1.0,
    "stopping": -0.15,
    "done": 0.0,
    "error": 0.0,
}
_RATE_WINDOW_S = 3.0
_MAX_RATE_TICKS = 4096
_JOIN_TIMEOUT_S = 1.5
_MIN_POLL_INTERVAL_S = 0.05
_DEFAULT_PAGE_PX_W = 240
_DEFAULT_PAGE_PX_H = 300
_MIN_PAGE_PX = 32
_MAX_MANIFEST_DOCS = 64
_MAX_ELEMENT_CHIPS = 5
_MAX_DETAIL_LEN = 60
_MAX_MODEL_LEN = 18
_HASH_SHORT_LEN = 8
_KEY_SHORT_LEN = 10
_DOC_SHA_FALLBACK_LEN = 12
_MAX_LANG_LEN = 5
_MAX_EXT_LEN = 4
_MIN_UNIT_DUR_S = 0.05
_STAGE_COUNT = len(STAGE_SPECS)

_DEFAULT_READ_MODEL = "docling"
_UNSET_MODEL = "—"
_STOP_TICKER_MSG = "Stopping after in-flight units finish · Ctrl-C again to abort"
_STANDBY_DETAIL = "Standby · awaiting pipeline stages"

_AUX_BADGES: Mapping[str, str] = {
    "export": "EXP",
    "verify": "VER",
    "index": "IDX",
    "assets": "AST",
    "figures": "FIG",
    "questions": "QST",
    "describe": "DSC",
    "write": "WRT",
}

_REWIND_STAGES = frozenset({"export", "verify"})

_GENERIC_LABELS = frozenset(
    {
        "pdf",
        "epub",
        "html",
        "docx",
        "image",
        "img",
        "text",
        "txt",
        "markdown",
        "standard",
        "force_ocr",
        "native",
        "vlm",
        "none",
        "corpus",
        "edition",
    }
)

_SUFFIX_KINDS: Mapping[str, str] = {
    ".pdf": "pdf",
    ".epub": "epub",
    ".png": "img",
    ".jpg": "img",
    ".jpeg": "img",
    ".tif": "img",
    ".tiff": "img",
    ".webp": "img",
    ".html": "html",
    ".htm": "html",
    ".docx": "docx",
    ".doc": "docx",
    ".odt": "odt",
    ".md": "txt",
    ".txt": "txt",
}

_MEDIA_KINDS: Mapping[str, str] = {
    "pdf": "pdf",
    "epub": "epub",
    "html": "html",
    "docx": "docx",
    "image": "img",
    "markdown": "txt",
    "text": "txt",
}

_MODEL_TRIM_SUFFIXES: tuple[str, ...] = (
    "-4bit",
    "-8bit",
    "-bf16",
    "-fp16",
    "-qat",
    "-DWQ",
    "-Instruct",
)

_TRANSIENT_POLL_ERRORS = (
    OSError,
    WorkspaceError,
    ConfigError,
    duckdb.Error,
    ValueError,
    RuntimeError,
)
_HIDDEN_ROW_COLUMNS = frozenset({"docling_json"})
_SUMMARIZED_ROW_COLUMNS = ("svg_source", "structured_html")
_SUMMARIZE_ROW_AFTER = 200
_DECK_PAGE_DPI = 110.0
_DECK_PAGE_MAX_SIDE = 1200
_SQL_CURRENT_DOC = "select id from current_documents where doc_sha256 = ?"
_SQL_DOC_PATHS = "select distinct path from t_files where doc_sha256 = ? order by 1"
_SQL_DOC_RIGHTS = "select * from current_rights where doc_sha256 = ?"

_SQL_LEVELS = """
select
    (select count(*) from current_pages),
    (select count(*) from current_screens),
    (select count(*) from current_blocks),
    (select count(*) from current_elements),
    (select count(*) from current_qa_pairs),
    (select count(*) filter (where accepted) from current_qa_pairs),
    (select count(*) from current_judgments),
    (select count(*) filter (where verdict.passed) from current_judgments)
"""

_SQL_MANIFEST = """
with file_paths as (
    select doc_sha256, min(path) as path
    from t_files
    group by doc_sha256
), page_counts as (
    select
        doc_sha256,
        count(*) as profiled_pages,
        count(*) filter (where route = 'force_ocr') as ocr_pages
    from current_pages
    group by doc_sha256
)
select
    d.doc_sha256,
    coalesce(f.path, d.doc_sha256) as path,
    d.media_type,
    coalesce(d.page_count, p.profiled_pages) as pages,
    coalesce(l.language, c.language, '') as lang,
    d.triage.verdict as verdict,
    comp.doc_sha256 is not null as composed,
    coalesce(p.ocr_pages, 0) as ocr_pages
from current_documents d
left join file_paths f on f.doc_sha256 = d.doc_sha256
left join page_counts p on p.doc_sha256 = d.doc_sha256
left join document_languages l on l.doc_sha256 = d.doc_sha256
left join current_catalog c on c.doc_sha256 = d.doc_sha256
left join current_compositions comp on comp.doc_sha256 = d.doc_sha256
order by coalesce(f.path, d.doc_sha256)
limit ?
"""

_SQL_LATEST_ELEMENT = (
    "select id from current_elements "
    "where page_no is not null and bbox is not null order by created_at desc, id desc limit 1"
)
_SQL_LATEST_DOCUMENT = (
    "select doc_sha256 from current_documents "
    "where triage.verdict = 'accepted' order by created_at desc, id desc limit 1"
)

_LATEST_ROW_QUERIES: tuple[tuple[TableName, str], ...] = (
    ("qa_pairs", "select id from current_qa_pairs where accepted order by created_at desc, id desc limit 1"),
    ("elements", _SQL_LATEST_ELEMENT),
    ("pages", "select id from current_pages order by created_at desc, id desc limit 1"),
    ("assets", "select id from current_assets order by created_at desc, id desc limit 1"),
    ("documents", _SQL_LATEST_DOCUMENT),
)


@dataclass(frozen=True, slots=True)
class _PollRequest:
    root: Path
    sandbox: bool
    profile: str
    inline_images: bool
    target_px: tuple[int, int]
    prev_live_key: _LiveKey | None
    prev_snapshot: DeckSnapshot | None
    cached_png_keys: frozenset[PngCacheKey]


@dataclass(frozen=True, slots=True)
class _PollResult:
    levels: CassetteLevels
    docs: tuple[CassetteDoc, ...]
    sha_to_name: dict[str, str]
    models: tuple[str, str, str]
    live_key: _LiveKey | None
    live_page: CassetteLivePage | None
    live_page_updated: bool
    can_show_rows: bool
    png_entry: tuple[PngCacheKey, bytes] | None
    signer_fp: str = ""


@dataclass(frozen=True, slots=True)
class _ReadOnlyShowResult:
    table: str
    row: Mapping[str, Any]
    steps: tuple[Mapping[str, Any], ...]
    paths: tuple[str, ...]
    rights: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class _ReadOnlyWorkspace:
    root: Path
    config: WorkspaceConfig
    tables: TableStore
    objects: ObjectStore
    con: duckdb.DuckDBPyConnection


@dataclass(slots=True)
class _ReelDynamics:
    wind_frac: float = _WIND_MIN
    rew_start_wind: float | None = None
    rewound: bool = False
    angle_l: float = 0.0
    angle_r: float = _INITIAL_RIGHT_PHASE
    last_snapshot_at: float | None = None
    flip_angles_mirrored: bool = False


class CassetteTracker:
    """Thread-safe dual-protocol progress tracker and background DuckDB poller for the Cassette Deck.

    Implements both `ProgressCallback` (`__call__`) and `StageEventSink` (`on_stage_event`,
    `on_interrupt`) while maintaining a `LiveDeckState` projection for seamless small-terminal
    resizing and zero-I/O snapshots for the 20fps render loop.
    """

    def __init__(
        self,
        command: str = "c2m pipeline",
        *,
        profile: str = "",
        workspace_root: Path | None = None,
        input_paths: Sequence[Path] = (),
        sandbox: bool = True,
    ) -> None:
        """Initialize the tracker with optional workspace path and pre-ingest file hints."""
        self._command = command
        self._profile = profile
        self._workspace_root = workspace_root.expanduser().resolve() if workspace_root is not None else None
        self._sandbox = sandbox
        self._workspace_label = (
            (self._workspace_root.name or str(self._workspace_root))
            if self._workspace_root is not None
            else "workspace"
        )

        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._stages: list[CassetteStage] = _initial_stages()
        self._stage_started_at: dict[int, float] = {}
        self._live_stages: dict[str, LiveStageState] = {}
        self._live_order: list[str] = []

        self._active_stage_idx = 0
        self._active_stage_name = ""
        self._active_done = 0
        self._active_total = 0
        self._active_doc = ""
        self._has_activity = False
        self._saw_side_a = False
        self._flipped_to_b = False
        self._flip_started_at: float | None = None
        self._side: Literal["A", "B"] = "A"
        self._reels = _ReelDynamics()

        self._stopping = False
        self._settled = False
        self._failed_detail: str | None = None
        self._export_id = ""
        self._can_show_rows = False
        self._can_verify_export = False
        self._signer_fp = ""
        self._last_mode: TransportMode = "standby"
        self._prev_mode: TransportMode | None = None
        self._mode_changed_at: float = self._started_at - 1.0
        self._status_detail = _STANDBY_DETAIL

        self._updates = 0
        self._ticks: deque[float] = deque(maxlen=_MAX_RATE_TICKS)
        self._last_progress_sig: tuple[str, int, int] | None = None
        self._ticker: deque[CassetteTickerEntry] = deque(maxlen=MAX_TICKER_ENTRIES)

        self._input_docs: tuple[CassetteDoc, ...] = _discover_input_docs(input_paths)
        self._workspace_docs: tuple[CassetteDoc, ...] = ()
        self._sha_to_name: dict[str, str] = {}
        self._levels = CassetteLevels()
        self._read_model = _DEFAULT_READ_MODEL
        self._gen_model = _UNSET_MODEL
        self._judge_model = "off" if profile == "quick" else _UNSET_MODEL
        self._init_poller_state()

    def _init_poller_state(self) -> None:
        self._live_page: CassetteLivePage | None = None
        self._live_key: _LiveKey | None = None
        self._png_cache: OrderedDict[PngCacheKey, bytes] = OrderedDict()
        self._target_px: tuple[int, int] = (_DEFAULT_PAGE_PX_W, _DEFAULT_PAGE_PX_H)
        self._inline_images = False
        self._poll_interval = DEFAULT_POLL_INTERVAL
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._poller: threading.Thread | None = None

    def __call__(self, stage: str, done: int, total: int) -> None:
        """Record a `ProgressCallback` update from any pipeline stage or helper."""
        now = time.monotonic()
        wake = False
        with self._lock:
            idx = rail_index_for(stage)
            self._record_progress_tick(stage, done, total, now=now)
            self._last_progress_sig = (stage, done, total)
            self._activate_stage_index(idx, stage, now=now)
            self._active_done = done
            self._active_total = total

            finished = total > 0 and done >= total
            if _is_rewind_stage(stage):
                self._record_rewind_ticker(stage, idx, done=done, finished=finished)
            elif _should_update_stage_slot(stage, self._stages[idx]):
                prev = self._stages[idx]
                dur = max(0.0, now - self._stage_started_at.get(idx, now)) if finished else prev.duration_s
                self._stages[idx] = replace(
                    prev,
                    done=done,
                    total=total,
                    duration_s=dur,
                    status="done" if finished else "active",
                )

            if not self._stopping and not self._settled and self._failed_detail is None:
                self._status_detail = f"{stage} · {done}/{total}"
            self._sync_mode_locked(now)
            wake = finished
        if wake:
            self._wake_event.set()

    def on_stage_event(self, event: StageEvent) -> None:
        """Handle a structured `StageEvent` from `Runner`."""
        now = time.monotonic()
        wake = False
        with self._lock:
            if event.kind == "stage_start":
                self._handle_stage_start(event, now)
            elif event.kind == "unit_done":
                self._handle_unit_done(event, now)
            elif event.kind == "unit_failed":
                self._handle_unit_failed(event, now)
            elif event.kind == "stage_done":
                self._handle_stage_done(event, now)
                wake = True
            elif event.kind == "interrupt_requested":
                self._mark_stopping_locked()
            self._sync_mode_locked(now)
        if wake:
            self._wake_event.set()

    def on_interrupt(self) -> bool:
        """Enter stopping state and claim interrupt notice rendering so `Runner` stays quiet."""
        now = time.monotonic()
        with self._lock:
            self._mark_stopping_locked()
            self._sync_mode_locked(now)
        return True

    def mark_settled(
        self,
        export_id: str = "",
        *,
        can_show_rows: bool = False,
        can_verify_export: bool = False,
    ) -> None:
        """Mark the pipeline run cleanly settled and ready for optional Act 4 handoff."""
        now = time.monotonic()
        with self._lock:
            already_settled = self._settled
            prev_export = self._export_id
            self._settled = True
            self._stopping = False
            self._failed_detail = None
            if self._reels.rewound:
                self._reels.wind_frac = _WIND_MIN
            if export_id:
                self._export_id = export_id
            if can_show_rows:
                self._can_show_rows = True
            if can_verify_export:
                self._can_verify_export = True
            if not already_settled or (export_id and export_id != prev_export):
                msg = f"EXPORT VERIFIED · {export_id}" if export_id else "Pipeline settled"
                self._status_detail = msg
                self._append_ticker("C2M", msg, "ok")
            self._sync_mode_locked(now)

    def mark_failed(self, detail: str) -> None:
        """Record a terminal pipeline failure without breaking the TUI teardown path."""
        cleaned = _clean_detail(detail) or "Pipeline failed"
        now = time.monotonic()
        with self._lock:
            self._failed_detail = cleaned
            self._settled = False
            self._status_detail = cleaned
            self._append_ticker("ERR", cleaned, "error")
            self._sync_mode_locked(now)

    def set_live_page_target_px(self, width_px: int, height_px: int) -> None:
        """Tell the background poller what pixel dimensions to rasterize `LIVE PAGE` at."""
        target = (max(_MIN_PAGE_PX, width_px), max(_MIN_PAGE_PX, height_px))
        wake = False
        with self._lock:
            if target != self._target_px:
                self._target_px = target
                wake = self._inline_images
        if wake:
            self._wake_event.set()

    def set_inline_images(self, *, enabled: bool) -> None:
        """Enable or disable background PNG rasterization for inline terminal graphics."""
        wake = False
        with self._lock:
            changed = self._inline_images != enabled
            self._inline_images = enabled
            wake = enabled and changed
        if wake:
            self._wake_event.set()

    def start_polling(
        self,
        *,
        inline_images: bool = False,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
    ) -> None:
        """Start the low-frequency daemon poller thread if a workspace root is configured."""
        if self._workspace_root is None:
            return
        with self._lock:
            self._inline_images = inline_images
            self._poll_interval = max(_MIN_POLL_INTERVAL_S, poll_interval)
            if self._poller is not None and self._poller.is_alive():
                self._wake_event.set()
                return
            self._stop_event.clear()
            self._wake_event.clear()
            worker = threading.Thread(
                target=self._poll_loop,
                name="c2m-cassette-telemetry",
                daemon=True,
            )
            self._poller = worker
        worker.start()

    def stop_polling(self, *, timeout: float = _JOIN_TIMEOUT_S) -> None:
        """Stop the background poller thread cleanly; safe to call repeatedly."""
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            worker = self._poller
            self._poller = None
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=timeout)

    def poll_once(self) -> bool:
        """Run one read-only DuckDB/Lance poll cycle off-lock and apply fresh telemetry."""
        req = self._build_poll_request()
        if req is None:
            return False
        result = _poll_workspace(req)
        if result is None:
            return False
        self._apply_poll_result(result)
        return True

    def snapshot(
        self,
        *,
        inline_images: bool = False,
        reel_style: ReelStyle = "braille",
    ) -> CassetteState:
        """Return a pure lock-read `CassetteState` snapshot with zero disk or DB I/O."""
        now = time.monotonic()
        wake = False
        with self._lock:
            if inline_images and not self._inline_images:
                self._inline_images = True
                wake = True
            self._prune_ticks_locked(now)
            recent_rate = len(self._ticks) / _RATE_WINDOW_S
            mode, side, flip_progress = self._sync_mode_locked(now)
            stages = tuple(self._stages)
            dt = 0.0 if self._reels.last_snapshot_at is None else now - self._reels.last_snapshot_at
            if not math.isfinite(dt) or dt < 0.0:
                dt = 0.0
            self._reels.last_snapshot_at = now
            wind_frac = self._update_wind_locked(
                stages,
                mode=mode,
                side=side,
                flip_progress=flip_progress,
                dt=dt,
            )
            self._integrate_angles_locked(
                now=now,
                dt=dt,
                mode=mode,
                recent_rate=recent_rate,
                wind_frac=wind_frac,
            )
            raw_docs = self._workspace_docs or self._input_docs
            docs = _apply_active_doc_status(raw_docs, self._active_doc, mode)
            state = CassetteState(
                command=self._command,
                profile=self._profile,
                workspace_label=self._workspace_label,
                read_model=self._read_model,
                gen_model=self._gen_model,
                judge_model=self._judge_model,
                mode=mode,
                side=side,
                flip_progress=flip_progress,
                active_stage_idx=self._active_stage_idx,
                active_stage_name=self._active_stage_name,
                active_done=self._active_done,
                active_total=self._active_total,
                active_doc=self._active_doc,
                started_at=self._started_at,
                now=now,
                recent_rate=recent_rate,
                total_updates=self._updates,
                wind_frac=wind_frac,
                docs=docs,
                stages=stages,
                levels=self._levels,
                live_page=self._live_page,
                ticker=tuple(self._ticker),
                status_detail=self._status_detail,
                inline_images=inline_images,
                reel_style=reel_style,
                can_show_rows=self._can_show_rows,
                export_id=self._export_id,
                angle_l=self._reels.angle_l,
                angle_r=self._reels.angle_r,
                prev_mode=self._prev_mode,
                mode_age=max(0.0, now - self._mode_changed_at),
                can_verify_export=self._can_verify_export,
                signer_fp=self._signer_fp,
            )
        if wake:
            self._wake_event.set()
        return state

    def live_state(self) -> LiveDeckState:
        """Return a `LiveDeckState` compatible with compact 15-row `render_live()`."""
        now = time.monotonic()
        with self._lock:
            self._prune_ticks_locked(now)
            return LiveDeckState(
                command=self._command,
                active_stage=self._active_stage_name,
                stages=tuple(self._live_stages[name] for name in self._live_order),
                started_at=self._started_at,
                now=now,
                total_updates=self._updates,
                recent_rate=len(self._ticks) / _RATE_WINDOW_S,
            )

    def live_page_png(
        self,
        width_px: int | None = None,
        height_px: int | None = None,
    ) -> bytes | None:
        """Return pre-rendered PNG bytes for the current `live_page` from the LRU cache (zero I/O)."""
        wake = False
        with self._lock:
            live_page = self._live_page
            if live_page is None or live_page.snapshot is None:
                return None
            snap = live_page.snapshot
            w = self._target_px[0] if width_px is None else max(_MIN_PAGE_PX, width_px)
            h = self._target_px[1] if height_px is None else max(_MIN_PAGE_PX, height_px)
            key = _png_cache_key(snap, w, h)
            cached = self._png_cache.get(key)
            if cached is not None:
                self._png_cache.move_to_end(key)
                return cached
            if width_px is not None and height_px is not None and (w, h) != self._target_px:
                self._target_px = (w, h)
                wake = self._inline_images
        if wake:
            self._wake_event.set()
        return None

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            self.poll_once()
            self._wake_event.wait(timeout=self._poll_interval)
            self._wake_event.clear()

    def _build_poll_request(self) -> _PollRequest | None:
        if self._workspace_root is None:
            return None
        with self._lock:
            return _PollRequest(
                root=self._workspace_root,
                sandbox=self._sandbox,
                profile=self._profile,
                inline_images=self._inline_images,
                target_px=self._target_px,
                prev_live_key=self._live_key,
                prev_snapshot=self._live_page.snapshot if self._live_page is not None else None,
                cached_png_keys=frozenset(self._png_cache.keys()),
            )

    def _apply_poll_result(self, result: _PollResult) -> None:
        with self._lock:
            self._levels = result.levels
            if result.docs:
                self._workspace_docs = result.docs
            if result.sha_to_name:
                self._sha_to_name = result.sha_to_name
            self._read_model, self._gen_model, self._judge_model = result.models
            if result.can_show_rows:
                self._can_show_rows = True
            self._signer_fp = result.signer_fp
            if result.live_page_updated:
                self._live_key = result.live_key
                self._live_page = result.live_page
            if result.png_entry is not None:
                key, data = result.png_entry
                self._png_cache[key] = data
                self._png_cache.move_to_end(key)
                while len(self._png_cache) > MAX_PNG_CACHE:
                    self._png_cache.popitem(last=False)

    def _handle_stage_start(self, event: StageEvent, now: float) -> None:
        self._consume_or_record_tick_locked(event, now)
        idx = rail_index_for(event.stage)
        self._activate_stage_index(idx, event.stage, now=now)
        self._stage_started_at[idx] = now
        self._active_done = event.done
        self._active_total = event.total
        if _should_update_stage_slot(event.stage, self._stages[idx]):
            self._stages[idx] = replace(
                self._stages[idx],
                done=event.done,
                total=event.total,
                cached=event.cached,
                failed=event.failed,
                status="active",
            )
        if not self._stopping and not self._settled and self._failed_detail is None:
            self._status_detail = f"{event.stage} · {event.done}/{event.total}"
        self._append_ticker(_stage_badge(event.stage, idx), _format_stage_start_msg(event), "info")

    def _handle_unit_done(self, event: StageEvent, now: float) -> None:
        self._consume_or_record_tick_locked(event, now)
        idx = rail_index_for(event.stage)
        self._activate_stage_index(idx, event.stage, now=now)
        self._active_done = event.done
        self._active_total = event.total
        doc_name, target = _resolve_unit_target(event.unit_key, event.label, self._sha_to_name)
        if doc_name:
            self._active_doc = doc_name
        if _should_update_stage_slot(event.stage, self._stages[idx]):
            prev = self._stages[idx]
            self._stages[idx] = replace(
                prev,
                done=event.done,
                total=max(event.total, prev.total),
                failed=event.failed,
                status="active",
            )
        if not self._stopping and not self._settled and self._failed_detail is None:
            suffix = f" · {doc_name}" if doc_name else ""
            self._status_detail = f"{event.stage} · {event.done}/{event.total}{suffix}"
        self._append_ticker(_stage_badge(event.stage, idx), _format_unit_done_msg(event, target), "ok")

    def _handle_unit_failed(self, event: StageEvent, now: float) -> None:
        self._consume_or_record_tick_locked(event, now)
        idx = rail_index_for(event.stage)
        self._activate_stage_index(idx, event.stage, now=now)
        self._active_done = event.done
        self._active_total = event.total
        doc_name, target = _resolve_unit_target(event.unit_key, event.label, self._sha_to_name)
        if doc_name:
            self._active_doc = doc_name
        if _should_update_stage_slot(event.stage, self._stages[idx]):
            prev = self._stages[idx]
            self._stages[idx] = replace(
                prev,
                done=event.done,
                total=max(event.total, prev.total),
                failed=event.failed,
                status="active",
            )
        if not self._stopping and not self._settled and self._failed_detail is None:
            self._status_detail = f"{event.stage} · {event.failed} failed"
        self._append_ticker(_stage_badge(event.stage, idx), _format_unit_failed_msg(event, target), "error")

    def _handle_stage_done(self, event: StageEvent, now: float) -> None:
        self._last_progress_sig = None
        idx = rail_index_for(event.stage)
        self._activate_stage_index(idx, event.stage, now=now)
        failed_stage = event.failed > 0 and (event.done == 0 or event.failed >= event.done)
        status: _StageStatus = "failed" if failed_stage else "done"
        dur = (
            event.duration_s
            if event.duration_s > 0.0
            else max(0.0, now - self._stage_started_at.get(idx, now))
        )
        self._finish_live_stage_locked(event, now)
        if _should_update_stage_slot(event.stage, self._stages[idx], finishing=True):
            prev = self._stages[idx]
            merged_status: _StageStatus = "failed" if (prev.status == "failed" or failed_stage) else status
            if _is_primary_stage(event.stage, idx) or prev.status == "pending":
                self._stages[idx] = replace(
                    prev,
                    done=event.done,
                    total=event.total,
                    cached=event.cached,
                    failed=prev.failed + event.failed if prev.status == "failed" else event.failed,
                    duration_s=dur,
                    status=merged_status,
                )
            else:
                self._stages[idx] = replace(
                    prev,
                    failed=prev.failed + event.failed,
                    duration_s=prev.duration_s + dur,
                    status=merged_status,
                )
        self._active_done = event.done
        self._active_total = event.total
        level: _TickerLevel = "error" if failed_stage else ("warn" if event.failed > 0 else "ok")
        self._append_ticker(
            _stage_badge(event.stage, idx),
            _format_stage_done_msg(event, failed_stage=failed_stage),
            level,
        )

    def _mark_stopping_locked(self) -> None:
        if not self._stopping:
            self._stopping = True
            self._status_detail = _STOP_TICKER_MSG
            self._append_ticker("INT", _STOP_TICKER_MSG, "warn")

    def _activate_stage_index(self, idx: int, stage_name: str, *, now: float) -> None:
        prev_stage_name = self._active_stage_name
        was_rewind = _is_rewind_stage(prev_stage_name)
        is_rewind = _is_rewind_stage(stage_name)
        if is_rewind and stage_name != prev_stage_name:
            if was_rewind:
                self._reels.rew_start_wind = self._reels.wind_frac
            else:
                cur_wind = (
                    _compute_side_wind(self._stages, active_idx=self._active_stage_idx, side=self._side)
                    if self._has_activity
                    else _WIND_MIN
                )
                self._reels.rew_start_wind = cur_wind if cur_wind > _WIND_MIN + _REW_MIN_DELTA else _WIND_MAX
                self._reels.wind_frac = self._reels.rew_start_wind
            self._reels.rewound = True
        elif not is_rewind:
            self._reels.rew_start_wind = None
            self._reels.rewound = False

        self._has_activity = True
        self._active_stage_idx = idx
        self._active_stage_name = stage_name
        if is_rewind:
            return
        if idx < _SIDE_B_START_IDX:
            self._saw_side_a = True
            self._side = "A"
            return
        if self._saw_side_a and not self._flipped_to_b:
            self._flipped_to_b = True
            self._flip_started_at = now
            self._append_ticker("FLIP", "Side A → Side B · flipping cassette", "info")
        self._side = "B"

    def _consume_or_record_tick_locked(self, event: StageEvent, now: float) -> None:
        sig = (event.stage, event.done, event.total)
        if self._last_progress_sig == sig:
            self._last_progress_sig = None
            return
        self._last_progress_sig = None
        self._record_progress_tick(event.stage, event.done, event.total, now=now)

    def _record_progress_tick(self, stage: str, done: int, total: int, *, now: float) -> None:
        self._updates += 1
        self._ticks.append(now)
        self._prune_ticks_locked(now)
        prev = self._live_stages.get(stage)
        reset = prev is None or done < prev.done or prev.finished
        st_start = now if prev is None or reset else prev.started_at
        if stage not in self._live_stages:
            self._live_order.append(stage)
        self._live_stages[stage] = LiveStageState(
            name=stage,
            done=done,
            total=total,
            started_at=st_start,
            updated_at=now,
            finished=total > 0 and done >= total,
        )

    def _finish_live_stage_locked(self, event: StageEvent, now: float) -> None:
        prev = self._live_stages.get(event.stage)
        st_start = prev.started_at if prev is not None else max(self._started_at, now - event.duration_s)
        done = event.cached if event.done == 0 and event.total == 0 and event.cached > 0 else event.done
        total = event.cached if event.done == 0 and event.total == 0 and event.cached > 0 else event.total
        if event.stage not in self._live_stages:
            self._live_order.append(event.stage)
        self._live_stages[event.stage] = LiveStageState(
            name=event.stage,
            done=done,
            total=total,
            started_at=st_start,
            updated_at=now,
            finished=True,
        )

    def _record_rewind_ticker(self, stage: str, idx: int, *, done: int, finished: bool) -> None:
        badge = _stage_badge(stage, idx)
        if done == 0 and not finished:
            self._append_ticker(badge, f"{stage} started", "info")
        elif finished:
            self._append_ticker(badge, f"{stage} complete", "ok")

    def _sync_mode_locked(self, now: float) -> tuple[TransportMode, Literal["A", "B"], float]:
        mode, side, progress = self._transport_state_locked(now)
        if mode != self._last_mode:
            change_at = now
            if self._last_mode == "flip" and mode == "rec" and self._flip_started_at is not None:
                flip_end = self._flip_started_at + FLIP_DURATION
                if flip_end <= now:
                    change_at = flip_end
            self._prev_mode = self._last_mode
            self._last_mode = mode
            self._mode_changed_at = change_at
        return mode, side, progress

    def _transport_state_locked(self, now: float) -> tuple[TransportMode, Literal["A", "B"], float]:
        mode: TransportMode
        side: Literal["A", "B"] = self._side
        progress = 0.0
        if self._failed_detail is not None:
            mode = "error"
        elif self._settled:
            mode = "done"
        elif self._stopping:
            mode = "stopping"
        elif not self._has_activity:
            mode = "standby"
        elif self._flip_started_at is not None and 0.0 <= (now - self._flip_started_at) < FLIP_DURATION:
            progress = max(_FLIP_MIN_PROGRESS, (now - self._flip_started_at) / FLIP_DURATION)
            side = "A" if progress < _FLIP_MIDPOINT else "B"
            mode = "flip"
        elif _is_rewind_stage(self._active_stage_name):
            mode = "rew"
        else:
            mode = "rec" if self._side == "B" else "play"
        return mode, side, progress

    def _update_wind_locked(
        self,
        stages: Sequence[CassetteStage],
        *,
        mode: TransportMode,
        side: Literal["A", "B"],
        flip_progress: float,
        dt: float,
    ) -> float:
        reels = self._reels
        if mode == "standby":
            wind = _WIND_MIN
        elif mode == "done":
            wind = _WIND_MIN if reels.rewound else _WIND_MAX
        elif mode in ("stopping", "error"):
            wind = reels.wind_frac
        elif mode == "flip":
            wind = _WIND_MAX if flip_progress < _FLIP_MIDPOINT else _WIND_MIN
        elif mode == "rew":
            if self._active_total <= 0 or (self._active_total == 1 and self._active_done <= 0):
                wind = max(_WIND_MIN, reels.wind_frac - _REW_DT_RATE * dt)
            else:
                start_w = reels.rew_start_wind if reels.rew_start_wind is not None else _WIND_MAX
                rew_frac = max(0.0, min(1.0, self._active_done / self._active_total))
                wind = start_w - (start_w - _WIND_MIN) * rew_frac
        else:
            wind = _compute_side_wind(stages, active_idx=self._active_stage_idx, side=side)
        reels.wind_frac = wind
        return wind

    def _integrate_angles_locked(
        self,
        *,
        now: float,
        dt: float,
        mode: TransportMode,
        recent_rate: float,
        wind_frac: float,
    ) -> None:
        reels = self._reels
        flip_past_mid = (
            self._flip_started_at is not None
            and (now - self._flip_started_at) >= FLIP_DURATION * _FLIP_MIDPOINT
        )
        if self._flipped_to_b and not reels.flip_angles_mirrored and flip_past_mid:
            reels.angle_l, reels.angle_r = -reels.angle_r, -reels.angle_l
            reels.flip_angles_mirrored = True

        spin_dir = _MODE_SPIN_DIR[mode]
        if spin_dir == 0.0 or dt <= 0.0:
            return
        r_left = math.sqrt(_PACK_R_MIN * _PACK_R_MIN + (1.0 - wind_frac) * _PACK_SPAN_SQ)
        r_right = math.sqrt(_PACK_R_MIN * _PACK_R_MIN + wind_frac * _PACK_SPAN_SQ)
        vel = _TAPE_BASE_VEL + _TAPE_RATE_GAIN * min(_TAPE_RATE_CAP, max(0.0, recent_rate))
        reels.angle_l += spin_dir * vel / max(1.0, r_left) * dt
        reels.angle_r += spin_dir * vel / max(1.0, r_right) * dt

    def _prune_ticks_locked(self, now: float) -> None:
        cutoff = now - _RATE_WINDOW_S
        while self._ticks and self._ticks[0] < cutoff:
            self._ticks.popleft()

    def _append_ticker(self, badge: str, message: str, level: _TickerLevel) -> None:
        self._ticker.append(
            CassetteTickerEntry(
                timestamp=time.strftime("%H:%M:%S"),
                badge=badge,
                message=message,
                level=level,
            )
        )


def _initial_stages() -> list[CassetteStage]:
    return [
        CassetteStage(
            index=idx,
            code=code,
            name=name,
            side=side,
            done=0,
            total=0,
            cached=0,
            failed=0,
            duration_s=0.0,
            status="pending",
        )
        for idx, (code, name, side) in enumerate(STAGE_SPECS)
    ]


def _stage_badge(stage_name: str, idx: int) -> str:
    tail = stage_name.strip().lower().rsplit(" ", 1)[-1]
    if tail in _AUX_BADGES:
        return _AUX_BADGES[tail]
    return STAGE_SPECS[idx][0]


def _is_primary_stage(stage_name: str, idx: int) -> bool:
    return stage_name.strip().lower().rsplit(" ", 1)[-1] == STAGE_SPECS[idx][1]


def _is_rewind_stage(stage_name: str) -> bool:
    return stage_name.strip().lower().rsplit(" ", 1)[-1] in _REWIND_STAGES


def _should_update_stage_slot(
    stage_name: str,
    slot: CassetteStage,
    *,
    finishing: bool = False,
) -> bool:
    if _is_rewind_stage(stage_name):
        return False
    if _is_primary_stage(stage_name, slot.index):
        return True
    return finishing or slot.status == "pending"


def _clean_detail(text: str, max_len: int = _MAX_DETAIL_LEN) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1] + "…"


def _resolve_unit_target(
    unit_key: str,
    label: str,
    sha_to_name: Mapping[str, str],
) -> tuple[str, str]:
    doc_name = ""
    page_suffix = ""
    if unit_key:
        head, _, tail = unit_key.partition(":")
        if head in sha_to_name:
            doc_name = sha_to_name[head]
            if tail.isdigit():
                page_suffix = f" p.{tail}"
        elif "/" in unit_key or "\\" in unit_key or Path(unit_key).suffix.lower() in _SUFFIX_KINDS:
            doc_name = Path(unit_key).name
    cleaned_label = label.strip()
    if not doc_name and cleaned_label and cleaned_label.lower() not in _GENERIC_LABELS:
        doc_name = cleaned_label
    if doc_name:
        return doc_name, f"{doc_name}{page_suffix}"
    if unit_key:
        short_key = f"{unit_key[:_KEY_SHORT_LEN]}…" if len(unit_key) > _KEY_SHORT_LEN else unit_key
        return "", f"{short_key} ({cleaned_label})" if cleaned_label else short_key
    return "", cleaned_label or "unit"


def _format_stage_start_msg(event: StageEvent) -> str:
    unit_word = "unit" if event.total == 1 else "units"
    if event.cached > 0:
        return f"{event.stage} started · {event.total} {unit_word} ({event.cached} cached)"
    return f"{event.stage} started · {event.total} {unit_word}"


def _format_unit_done_msg(event: StageEvent, target: str) -> str:
    parts = [target]
    if event.pages is not None and event.pages > 0:
        parts.append(f"{event.pages}p")
    if event.duration_s >= _MIN_UNIT_DUR_S:
        parts.append(f"{event.duration_s:.1f}s")
    if event.total > 0:
        parts.append(f"{event.done}/{event.total}")
    return " · ".join(parts)


def _format_unit_failed_msg(event: StageEvent, target: str) -> str:
    detail = _clean_detail(event.detail)
    if detail:
        return f"{target} failed · {detail}"
    return f"{target} failed ({event.failed})"


def _format_stage_done_msg(event: StageEvent, *, failed_stage: bool) -> str:
    if failed_stage:
        return f"{event.stage} failed · {event.failed} err · {event.duration_s:.1f}s"
    if event.done == 0 and event.cached > 0:
        return f"{event.stage} cached · {event.cached} units"
    parts = [f"{event.stage} done"]
    if event.done > 0:
        parts.append(f"{event.done} ok")
    if event.cached > 0:
        parts.append(f"{event.cached} cached")
    if event.failed > 0:
        parts.append(f"{event.failed} failed")
    if event.duration_s >= _MIN_UNIT_DUR_S:
        parts.append(f"{event.duration_s:.1f}s")
    return " · ".join(parts)


def _side_progress(stages: Sequence[CassetteStage], rel_active_idx: int) -> float:
    count = len(stages)
    if count <= 0:
        return 0.0
    completed = 0.0
    active_frac = 0.0
    for offset, stage in enumerate(stages):
        if stage.status in ("done", "failed"):
            completed += 1.0
        elif stage.status == "active":
            frac = min(1.0, stage.done / stage.total) if stage.total > 0 else 0.0
            completed += frac
            if offset == rel_active_idx:
                active_frac = frac
    if 0 <= rel_active_idx < count:
        active_slot = stages[rel_active_idx]
        if active_slot.status in ("done", "failed"):
            active_frac = 1.0
        position = max(completed, float(rel_active_idx) + active_frac)
    else:
        position = completed
    return max(0.0, min(1.0, position / float(count)))


def _compute_side_wind(
    stages: Sequence[CassetteStage],
    *,
    active_idx: int,
    side: Literal["A", "B"],
) -> float:
    if side == "A":
        frac = _side_progress(stages[:_SIDE_B_START_IDX], active_idx)
    else:
        frac = _side_progress(stages[_SIDE_B_START_IDX:], active_idx - _SIDE_B_START_IDX)
    return _WIND_MIN + frac * _WIND_SPAN


def _apply_active_doc_status(
    docs: Sequence[CassetteDoc],
    active_doc: str,
    mode: TransportMode,
) -> tuple[CassetteDoc, ...]:
    if not active_doc or mode in ("standby", "done", "error"):
        return tuple(docs)
    return tuple(
        replace(doc, status="active") if doc.name == active_doc and doc.status != "quarantined" else doc
        for doc in docs
    )


def _kind_from_suffix(suffix: str) -> str:
    lower = suffix.lower()
    if lower in _SUFFIX_KINDS:
        return _SUFFIX_KINDS[lower]
    cleaned = lower.lstrip(".")
    return cleaned[:_MAX_EXT_LEN] if cleaned else "doc"


def _kind_from_media(media_type: str, pages: int | None, ocr_pages: int) -> str:
    lower = media_type.strip().lower()
    if lower == "pdf" and pages is not None and pages > 0 and ocr_pages >= pages:
        return "scan"
    if lower in _MEDIA_KINDS:
        return _MEDIA_KINDS[lower]
    return lower[:_MAX_EXT_LEN] if lower else "doc"


def _discover_input_docs(input_paths: Sequence[Path]) -> tuple[CassetteDoc, ...]:
    docs: list[CassetteDoc] = []
    seen: set[str] = set()
    for raw_path in input_paths:
        if len(docs) >= _MAX_MANIFEST_DOCS:
            break
        _collect_input_path(raw_path.expanduser(), docs, seen)
    return tuple(docs)


def _collect_input_path(path: Path, docs: list[CassetteDoc], seen: set[str]) -> None:
    try:
        is_dir = path.is_dir()
    except OSError:
        is_dir = False
    if not is_dir:
        _append_input_doc(path, docs, seen)
        return
    try:
        entries = sorted(path.rglob("*"))
    except OSError:
        return
    for entry in entries:
        if len(docs) >= _MAX_MANIFEST_DOCS:
            break
        if any(part.startswith(".") for part in entry.relative_to(path).parts):
            continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        _append_input_doc(entry, docs, seen)


def _append_input_doc(path: Path, docs: list[CassetteDoc], seen: set[str]) -> None:
    name = path.name
    if not name or name.startswith(".") or name in seen:
        return
    seen.add(name)
    docs.append(
        CassetteDoc(
            name=name,
            pages=None,
            kind=_kind_from_suffix(path.suffix),
            lang="",
            status="pending",
        )
    )


def _short_model_label(model: str) -> str:
    cleaned = model.strip().split("@", 1)[0]
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    for suffix in _MODEL_TRIM_SUFFIXES:
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
            cleaned = cleaned[: -len(suffix)]
    if not cleaned:
        return "off"
    if len(cleaned) <= _MAX_MODEL_LEN:
        return cleaned
    return cleaned[: _MAX_MODEL_LEN - 1] + "…"


def _model_labels(config: WorkspaceConfig, profile: str) -> tuple[str, str, str]:
    if config.escalate.mode == "vlm-all" and config.escalate.readers:
        first_reader = config.escalate.readers[0]
        reader_cfg = config.readers.get(first_reader)
        read_model = _short_model_label(reader_cfg.model) if reader_cfg is not None else first_reader
    else:
        read_model = f"docling/{config.parse.device}"

    export_profile = config.exports.get(profile) if profile else None
    gen_off = export_profile is not None and not export_profile.recipes
    gen_model = "off" if gen_off else _short_model_label(config.generator.model)
    judge_off = export_profile is not None and not export_profile.judge
    judge_model = "off" if judge_off else _short_model_label(config.judge.model)
    return read_model, gen_model, judge_model


def _build_live_page(snapshot: DeckSnapshot) -> CassetteLivePage:
    counts = Counter(el.label for el in snapshot.elements)
    summary = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:_MAX_ELEMENT_CHIPS])
    active_ids = tuple(el.ref for el in snapshot.elements if el.active)
    lang = "" if snapshot.language == "und" else snapshot.language
    sha_source = snapshot.doc_sha256 or snapshot.row_id
    return CassetteLivePage(
        doc_name=snapshot.short_file or snapshot.filename,
        page_no=snapshot.page_no,
        total_pages=snapshot.total_pages,
        width_pt=snapshot.width_pt,
        height_pt=snapshot.height_pt,
        lang=lang,
        sha_short=sha_source[:_HASH_SHORT_LEN],
        elements=snapshot.elements,
        active_ids=active_ids,
        element_summary=summary,
        lock_label=_live_page_lock_label(snapshot),
        can_render_png=snapshot.can_render_page,
        snapshot=snapshot,
    )


def _live_page_lock_label(snapshot: DeckSnapshot) -> str:
    if snapshot.table == "qa_pairs":
        if snapshot.proof_mode == "dual":
            return "2 PROOFS"
        if snapshot.proof_mode in ("visual_only", "text_only"):
            return "1 PROOF"
        return snapshot.judge.verdict if snapshot.judge.judged else "SYNTH"
    if snapshot.media_type == "epub" and snapshot.printed_page:
        return snapshot.printed_page.upper()
    return "PARSED" if snapshot.elements else "PROFILED"


def _png_cache_key(snapshot: DeckSnapshot, width_px: int, height_px: int) -> PngCacheKey:
    active_refs = tuple(el.ref for el in snapshot.elements if el.active)
    return (snapshot.doc_sha256, snapshot.page_no, snapshot.row_id, active_refs, width_px, height_px)


def _workspace_tables_ready(root: Path) -> bool:
    if not (root / CONFIG_FILE).is_file():
        return False
    tables_dir = root / "tables"
    return all((tables_dir / f"{name}.lance").is_dir() for name in TABLES)


def _query_levels(con: duckdb.DuckDBPyConnection) -> tuple[CassetteLevels, int]:
    row = con.execute(_SQL_LEVELS).fetchone()
    if row is None:
        return CassetteLevels(), 0
    pages = int(row[0] or 0)
    screens = int(row[1] or 0)
    blocks = int(row[2] or 0)
    elements = int(row[3] or 0)
    pairs = int(row[4] or 0)
    qa_accepted = int(row[5] or 0)
    judged_total = int(row[6] or 0)
    judged_supported = int(row[7] or 0)
    accepted = judged_supported if judged_total > 0 else qa_accepted
    return (
        CassetteLevels(
            pages=pages,
            screens=screens,
            blocks=blocks,
            elements=elements,
            pairs=pairs,
            accepted=accepted,
        ),
        judged_total,
    )


def _query_manifest(
    con: duckdb.DuckDBPyConnection,
) -> tuple[tuple[CassetteDoc, ...], dict[str, str]]:
    rows = con.execute(_SQL_MANIFEST, [_MAX_MANIFEST_DOCS]).fetchall()
    docs: list[CassetteDoc] = []
    sha_to_name: dict[str, str] = {}
    for doc_sha, raw_path, media_type, raw_pages, raw_lang, verdict, composed, raw_ocr in rows:
        sha = str(doc_sha)
        path_str = str(raw_path or "")
        name = Path(path_str).name if path_str and path_str != sha else sha[:_DOC_SHA_FALLBACK_LEN]
        sha_to_name[sha] = name
        pages = int(raw_pages) if raw_pages is not None and int(raw_pages) > 0 else None
        ocr_pages = int(raw_ocr or 0)
        lang_str = str(raw_lang or "").strip()
        lang = "" if lang_str == "und" else lang_str[:_MAX_LANG_LEN]
        status: _DocStatus = (
            "quarantined" if str(verdict) == "quarantined" else ("done" if bool(composed) else "pending")
        )
        docs.append(
            CassetteDoc(
                name=name,
                pages=pages,
                kind=_kind_from_media(str(media_type or ""), pages, ocr_pages),
                lang=lang,
                status=status,
            )
        )
    return tuple(docs), sha_to_name


def _query_latest_row(con: duckdb.DuckDBPyConnection) -> tuple[TableName, str] | None:
    for table_name, query in _LATEST_ROW_QUERIES:
        row = con.execute(query).fetchone()
        if row is not None and row[0]:
            return table_name, str(row[0])
    return None


def _load_read_only_shown(
    ctx: _ReadOnlyWorkspace,
    table_name: TableName,
    row_id: str,
) -> _ReadOnlyShowResult:
    model = TABLES[table_name]
    column = "doc_sha256" if table_name == "documents" else "id"
    matches = ctx.tables.dataset(table_name).to_table(filter=f"{column} = {quote(row_id)}").to_pylist()
    if table_name == "documents":
        current = ctx.con.execute(_SQL_CURRENT_DOC, [row_id]).fetchall()
        matches = [row for row in matches if (row["id"],) in current] or matches
    if not matches:
        raise WorkspaceError(f"no row in {table_name} matches {row_id}")
    row = model.model_validate(matches[-1])
    lineage = row.lineage if isinstance(row, ObjectRow) else None
    doc: str | None = getattr(row, "doc_sha256", None)
    if doc is None and lineage is not None and lineage.sources:
        doc = lineage.sources[0].doc_sha256
    paths: tuple[str, ...] = ()
    rights: dict[str, Any] | None = None
    if doc is not None:
        paths = tuple(str(path) for (path,) in ctx.con.execute(_SQL_DOC_PATHS, [doc]).fetchall())
        current_rights = ctx.con.execute(_SQL_DOC_RIGHTS, [doc]).to_arrow_table().to_pylist()
        if current_rights:
            rights = {key: None if val is None else str(val) for key, val in current_rights[0].items()}
    visible = row.model_dump(mode="json", exclude=set(_HIDDEN_ROW_COLUMNS))
    for col in _SUMMARIZED_ROW_COLUMNS:
        val = visible.get(col)
        if isinstance(val, str) and len(val) > _SUMMARIZE_ROW_AFTER:
            visible[col] = f"<{len(val):,} chars>"
    steps = tuple(step.model_dump(mode="json") for step in lineage.steps) if lineage is not None else ()
    return _ReadOnlyShowResult(table_name, visible, steps, paths, rights)


def _load_deck_snapshot(
    ctx: _ReadOnlyWorkspace,
    table_name: TableName,
    row_id: str,
) -> DeckSnapshot:
    shown = _load_read_only_shown(ctx, table_name, row_id)
    signer_fp: str | None = None
    pub = public_key_path(ctx.config.signing.path)
    if pub.is_file():
        signer_fp = key_fingerprint(pub)
    return build_deck_snapshot(ctx.con, ctx.objects, shown, signer_fingerprint=signer_fp)


def _render_pdf_page_image(
    ctx: _ReadOnlyWorkspace,
    doc_sha256: str,
    page_no: int,
) -> PageImage | None:
    try:
        media, _ = paged(ctx.con, doc_sha256, page_no)
        path = ctx.objects.path_of(doc_sha256)
        readable = (ctx.root / "objects", ctx.root / "tables", *model_cache_dirs())
        with Sandbox(ctx.config.sandbox, readable, ()) as sandbox:
            reply = sandbox.call(
                render_page_image,
                path,
                media,
                page_no,
                _DECK_PAGE_DPI,
                _DECK_PAGE_MAX_SIDE,
                None,
                decode=RenderedPage.model_validate,
            )
            return page_image_of(reply, max_side=_DECK_PAGE_MAX_SIDE)
    except (*_TRANSIENT_POLL_ERRORS, UnitError, WorkerError):
        return None


def _render_live_png(
    ctx: _ReadOnlyWorkspace,
    snapshot: DeckSnapshot,
    target_px: tuple[int, int],
) -> bytes | None:
    try:
        if snapshot.media_type in PAGED_MEDIA_TYPES and snapshot.doc_sha256:
            page_img = _render_pdf_page_image(ctx, snapshot.doc_sha256, snapshot.page_no)
            if page_img is not None:
                boxes = tuple(
                    DeckBox(
                        ref=el.ref,
                        label=el.label,
                        left=el.left,
                        top=el.top,
                        right=el.right,
                        bottom=el.bottom,
                        active=el.active,
                        tag=el.tag,
                    )
                    for el in snapshot.elements
                )
                return annotate_page_png(page_img, boxes, max_width=target_px[0], max_height=target_px[1])
        if snapshot.page_asset_path is not None and snapshot.page_asset_path.is_file():
            return frame_asset_png(
                snapshot.page_asset_path.read_bytes(),
                max_width=target_px[0],
                max_height=target_px[1],
                label=snapshot.printed_page,
            )
    except (*_TRANSIENT_POLL_ERRORS, UnitError, WorkerError):
        return None
    return None


def _resolve_live_page_and_png(
    ctx: _ReadOnlyWorkspace,
    req: _PollRequest,
    latest: tuple[TableName, str] | None,
    freshness: tuple[int, int],
) -> tuple[_LiveKey | None, CassetteLivePage | None, bool, tuple[PngCacheKey, bytes] | None]:
    if latest is None:
        return None, None, False, None
    table_name, row_id = latest
    live_key: _LiveKey = (table_name, row_id, freshness[0], freshness[1])
    live_page: CassetteLivePage | None = None
    live_page_updated = False
    snapshot = req.prev_snapshot
    if live_key != req.prev_live_key or snapshot is None:
        try:
            snapshot = _load_deck_snapshot(ctx, table_name, row_id)
        except _TRANSIENT_POLL_ERRORS:
            return req.prev_live_key, None, False, None
        live_page = _build_live_page(snapshot)
        live_page_updated = True
    png_entry: tuple[PngCacheKey, bytes] | None = None
    if req.inline_images and snapshot.can_render_page:
        png_key = _png_cache_key(snapshot, req.target_px[0], req.target_px[1])
        if png_key not in req.cached_png_keys:
            png = _render_live_png(ctx, snapshot, req.target_px)
            if png is not None:
                png_entry = (png_key, png)
    return live_key, live_page, live_page_updated, png_entry


def _poll_workspace(req: _PollRequest) -> _PollResult | None:
    if not _workspace_tables_ready(req.root):
        return None
    try:
        config = load_config(req.root / CONFIG_FILE)
        if not req.sandbox:
            config = config.model_copy(
                update={"sandbox": config.sandbox.model_copy(update={"enabled": False})}
            )
        models = _model_labels(config, req.profile)
        tables = TableStore(req.root)
        objects = ObjectStore(req.root)
        with closing(connect(tables)) as con:
            ctx = _ReadOnlyWorkspace(req.root, config, tables, objects, con)
            return _poll_with_connection(ctx, req, models)
    except _TRANSIENT_POLL_ERRORS:
        return None


def _poll_with_connection(
    ctx: _ReadOnlyWorkspace,
    req: _PollRequest,
    models: tuple[str, str, str],
) -> _PollResult:
    levels, judged_total = _query_levels(ctx.con)
    docs, sha_to_name = _query_manifest(ctx.con)
    latest = _query_latest_row(ctx.con)
    live_key, live_page, updated, png_entry = _resolve_live_page_and_png(
        ctx, req, latest, (levels.elements, judged_total)
    )
    pub = public_key_path(ctx.config.signing.path)
    signer_fp = key_fingerprint(pub) if pub.is_file() else ""
    return _PollResult(
        levels=levels,
        docs=docs,
        sha_to_name=sha_to_name,
        models=models,
        live_key=live_key,
        live_page=live_page,
        live_page_updated=updated,
        can_show_rows=latest is not None,
        png_entry=png_entry,
        signer_fp=signer_fp,
    )


__all__ = [
    "DEFAULT_POLL_INTERVAL",
    "FLIP_DURATION",
    "MAX_PNG_CACHE",
    "MAX_TICKER_ENTRIES",
    "CassetteTracker",
    "PngCacheKey",
]
