# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

import c2pa

from chaos_to_model.adapters.metadata import Signal
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.core.multimodal import MiningPolicy, strictest_policy

_MIME: dict[MediaType, str] = {
    MediaType.PDF: "application/pdf",
    MediaType.EPUB: "application/epub+zip",
    MediaType.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    MediaType.PPTX: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    MediaType.XLSX: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    MediaType.ODT: "application/vnd.oasis.opendocument.text",
    MediaType.ODP: "application/vnd.oasis.opendocument.presentation",
    MediaType.ODS: "application/vnd.oasis.opendocument.spreadsheet",
    MediaType.PNG: "image/png",
    MediaType.JPEG: "image/jpeg",
    MediaType.TIFF: "image/tiff",
    MediaType.WEBP: "image/webp",
}
_ASSERTIONS = ("cawg.training-mining", "c2pa.training-mining")
_USES = frozenset({"ai_training", "ai_generative_training", "ai_inference", "data_mining"})
_MAX_ERROR = 300


def read_credentials(path: Path, media: MediaType) -> tuple[tuple[Signal, ...], tuple[str, ...]]:
    mime = _MIME.get(media)
    if mime is None:
        return (), ()
    with path.open("rb") as stream:
        return _read_stream(stream, mime)


def read_bytes_credentials(data: bytes, mime: str) -> tuple[tuple[Signal, ...], tuple[str, ...]]:
    return _read_stream(io.BytesIO(data), mime)


def mining_policy(signals: Sequence[Signal]) -> MiningPolicy:
    policy: MiningPolicy = "unspecified"
    for signal in signals:
        if signal.value in {"allowed", "notAllowed", "constrained"}:
            candidate: MiningPolicy = (
                "notAllowed"
                if signal.value == "notAllowed"
                else ("constrained" if signal.value == "constrained" else "allowed")
            )
            policy = strictest_policy(policy, candidate)
    return policy


def _read_stream(stream: BinaryIO, mime: str) -> tuple[tuple[Signal, ...], tuple[str, ...]]:
    try:
        with c2pa.Reader(mime, stream) as reader:
            store: dict[str, Any] = json.loads(reader.json())
    except c2pa.C2paError.ManifestNotFound:
        return (), ()
    except c2pa.C2paError as error:
        return (), (f"c2pa: {type(error).__name__}: {error}"[:_MAX_ERROR],)
    manifest: dict[str, Any] = store.get("manifests", {}).get(store.get("active_manifest"), {})
    signals = [
        Signal(kind, str(entry["use"]), "c2pa")
        for assertion in manifest.get("assertions", [])
        if str(assertion.get("label", "")).startswith(_ASSERTIONS)
        for name, entry in sorted(assertion.get("data", {}).get("entries", {}).items())
        if (kind := name.partition(".")[2]) in _USES and isinstance(entry, dict) and "use" in entry
    ]
    return tuple(signals), ()
