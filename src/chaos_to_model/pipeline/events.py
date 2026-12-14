"""Structured stage and unit lifecycle events emitted by the pipeline runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

type StageEventKind = Literal[
    "stage_start",
    "unit_done",
    "unit_failed",
    "stage_done",
    "interrupt_requested",
]


@dataclass(frozen=True, slots=True)
class StageEvent:
    """Immutable telemetry event emitted at stage, unit, and interrupt boundaries."""

    kind: StageEventKind
    stage: str
    done: int = 0
    total: int = 0
    cached: int = 0
    failed: int = 0
    skipped: int = 0
    duration_s: float = 0.0
    unit_key: str = ""
    label: str = ""
    pages: int | None = None
    detail: str = ""


@runtime_checkable
class StageEventSink(Protocol):
    """Optional structured event observer implemented alongside `ProgressCallback`."""

    def on_stage_event(self, event: StageEvent) -> None:
        """Handle a structured pipeline lifecycle event."""
        ...

    def on_interrupt(self) -> bool:
        """Report whether the sink handles graceful interrupt notice rendering."""
        ...


__all__ = [
    "StageEvent",
    "StageEventKind",
    "StageEventSink",
]
