from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chaos_to_model.inspection.deck import (
        DeckCheck,
        DeckElement,
        DeckHop,
        DeckJudge,
        DeckSnapshot,
        DeckTextProof,
        DeckVisualProof,
        ProofMode,
        build_deck_snapshot,
    )
    from chaos_to_model.inspection.views import (
        DocumentView,
        PageView,
        Placement,
        document_view,
        page_view,
        paged,
    )
    from chaos_to_model.inspection.write import InspectedDocument, InspectedPage, write_document, write_page

_EXPORTS: dict[str, str] = {
    "DeckCheck": "chaos_to_model.inspection.deck",
    "DeckElement": "chaos_to_model.inspection.deck",
    "DeckHop": "chaos_to_model.inspection.deck",
    "DeckJudge": "chaos_to_model.inspection.deck",
    "DeckSnapshot": "chaos_to_model.inspection.deck",
    "DeckTextProof": "chaos_to_model.inspection.deck",
    "DeckVisualProof": "chaos_to_model.inspection.deck",
    "DocumentView": "chaos_to_model.inspection.views",
    "InspectedDocument": "chaos_to_model.inspection.write",
    "InspectedPage": "chaos_to_model.inspection.write",
    "PageView": "chaos_to_model.inspection.views",
    "Placement": "chaos_to_model.inspection.views",
    "ProofMode": "chaos_to_model.inspection.deck",
    "build_deck_snapshot": "chaos_to_model.inspection.deck",
    "document_view": "chaos_to_model.inspection.views",
    "page_view": "chaos_to_model.inspection.views",
    "paged": "chaos_to_model.inspection.views",
    "write_document": "chaos_to_model.inspection.write",
    "write_page": "chaos_to_model.inspection.write",
}
__all__ = [
    "DeckCheck",
    "DeckElement",
    "DeckHop",
    "DeckJudge",
    "DeckSnapshot",
    "DeckTextProof",
    "DeckVisualProof",
    "DocumentView",
    "InspectedDocument",
    "InspectedPage",
    "PageView",
    "Placement",
    "ProofMode",
    "build_deck_snapshot",
    "document_view",
    "page_view",
    "paged",
    "write_document",
    "write_page",
]


def __getattr__(name: str) -> object:
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        return getattr(import_module(module_name), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
