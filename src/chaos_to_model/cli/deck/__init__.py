"""Grand Signal Deck Live TUI for `c2m show` provenance inspection and live pipeline execution."""

from __future__ import annotations

from chaos_to_model.cli.deck.live_scene import (
    LIVE_HEIGHT,
    LiveDeckState,
    LiveStageState,
    rail_index_for,
    render_live,
)
from chaos_to_model.cli.deck.show_scene import DURATION, RenderOptions, render_show
from chaos_to_model.cli.deck.terminal import (
    BrowseRequest,
    InlineProtocol,
    MediaLoader,
    ShowRequest,
    browse_show,
    can_live_deck,
    can_show_deck,
    deck_mode,
    inline_protocol,
    live_progress,
    play_show,
    show_still,
    viewport_size,
)
from chaos_to_model.cli.deck.transition import (
    BROWSE_CASCADE_DURATION,
    CASCADE_DURATION,
    OPEN_CASCADE_DURATION,
    TRANSITION_NAME,
    ledger_tile_cascade,
)


def perform_show(request: ShowRequest | BrowseRequest) -> None:
    """Render **Grand Signal Deck Live** for a workspace row, optionally in interactive browser mode."""
    if isinstance(request, BrowseRequest):
        browse_show(request)
        return
    play_show(request)


__all__ = [
    "BROWSE_CASCADE_DURATION",
    "CASCADE_DURATION",
    "DURATION",
    "LIVE_HEIGHT",
    "OPEN_CASCADE_DURATION",
    "TRANSITION_NAME",
    "BrowseRequest",
    "InlineProtocol",
    "LiveDeckState",
    "LiveStageState",
    "MediaLoader",
    "RenderOptions",
    "ShowRequest",
    "browse_show",
    "can_live_deck",
    "can_show_deck",
    "deck_mode",
    "inline_protocol",
    "ledger_tile_cascade",
    "live_progress",
    "perform_show",
    "play_show",
    "rail_index_for",
    "render_live",
    "render_show",
    "show_still",
    "viewport_size",
]
