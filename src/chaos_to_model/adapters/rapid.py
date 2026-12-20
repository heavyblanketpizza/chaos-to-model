# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportMissingTypeStubs=false, reportAttributeAccessIssue=false

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rapidocr import RapidOCR
from rapidocr.ch_ppocr_rec import TextRecOutput
from rapidocr.main import RapidOCRError
from rapidocr.utils.process_img import map_boxes_to_original
from rapidocr.utils.typings import EngineType, LangDet, LangRec, ModelType, OCRVersion

from chaos_to_model.adapters.ocr import OcrLine
from chaos_to_model.scripts import script_of

MULTILINGUAL = "multilingual"
KOREAN = "korean"
_RECOGNIZERS: Mapping[str, tuple[LangRec, OCRVersion, ModelType]] = {
    MULTILINGUAL: (LangRec.CH, OCRVersion.PPOCRV6, ModelType.SMALL),
    KOREAN: (LangRec.KOREAN, OCRVersion.PPOCRV5, ModelType.MOBILE),
}
_READS: Mapping[str, tuple[str, ...]] = {
    MULTILINGUAL: (
        *("en-US", "fr-FR", "it-IT", "de-DE", "es-ES", "pt-BR", "tr-TR", "id-ID", "cs-CZ", "da-DK"),
        *("nl-NL", "no-NO", "ms-MY", "pl-PL", "ro-RO", "sv-SE", "vi-VT"),
        *("zh-Hans", "zh-Hant", "ja-JP"),
    ),
    KOREAN: ("ko-KR",),
}
_TEXT_SCORE = 0.5
_RETRY_SIDE = 1280


def recognize(image: Image.Image, languages: Sequence[str] | None = None) -> list[OcrLine]:
    reader = _reader(models_for(languages or ()))
    lines = reader.read(image)
    longer = max(image.size)
    if lines or longer <= _RETRY_SIDE:
        return lines
    scale = _RETRY_SIDE / longer
    smaller = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    return reader.read(smaller)


def supported_languages() -> tuple[str, ...]:
    return tuple(tag for tags in _READS.values() for tag in tags)


def models_for(languages: Sequence[str]) -> tuple[str, ...]:
    if not languages:
        return tuple(_RECOGNIZERS)
    wanted = {_primary(tag) for tag in languages}
    models = tuple(name for name, tags in _READS.items() if wanted & {_primary(tag) for tag in tags})
    unread = wanted - {_primary(tag) for name in models for tag in _READS[name]}
    if unread:
        raise ValueError(f"RapidOCR reads no {sorted(unread)}; it reads {list(supported_languages())}")
    return models


def ensure_models() -> None:
    _reader(tuple(_RECOGNIZERS))


def models_dir() -> Path:
    from docling.datamodel.settings import settings  # noqa: PLC0415

    return Path(settings.cache_dir) / "rapidocr"


@dataclass(frozen=True, slots=True)
class _Reader:
    engines: tuple[tuple[str, RapidOCR], ...]

    def read(self, image: Image.Image) -> list[OcrLine]:
        detector = self.engines[0][1]
        original: np.ndarray[Any, Any] = detector.load_img(image)
        height, width = original.shape[:2]
        prepared, record = detector.preprocess_img(original)
        try:
            crops, detected = detector.detect_and_crop(prepared, record)
            readings = {name: _readings(engine.recognize_txt(crops)) for name, engine in self.engines}
        except RapidOCRError:
            return []
        if detected.boxes is None:
            return []
        boxes = map_boxes_to_original(detected.boxes, record, height, width)
        lines: list[OcrLine] = []
        for index, box in enumerate(boxes):
            text, score = choose({name: read[index] for name, read in readings.items()})
            if text.strip() and score >= _TEXT_SCORE:
                lines.append(OcrLine(text=text, confidence=score, box=_normalized(box, width, height)))
        return lines


def choose(readings: Mapping[str, tuple[str, float]]) -> tuple[str, float]:
    korean, multilingual = readings.get(KOREAN), readings.get(MULTILINGUAL)
    if korean is None or multilingual is None:
        return next(iter(readings.values()))
    hangul = any(script_of(char) == "Hangul" for char in korean[0])
    if hangul and (korean[1] >= multilingual[1] or not multilingual[0].strip()):
        return korean
    return multilingual


@functools.cache
def _reader(models: tuple[str, ...]) -> _Reader:
    root, cuda = models_dir(), cuda_enabled()
    return _Reader(engines=tuple((name, _engine(name, root, cuda=cuda)) for name in models))


def _engine(model: str, root: Path, *, cuda: bool) -> RapidOCR:
    lang, version, size = _RECOGNIZERS[model]
    return RapidOCR(
        params={
            "Global.model_root_dir": root,
            "Global.log_level": "warning",
            "Global.use_cls": False,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.lang_type": LangDet.CH,
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": ModelType.SMALL,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": lang,
            "Rec.ocr_version": version,
            "Rec.model_type": size,
            "EngineConfig.onnxruntime.use_cuda": cuda,
        }
    )


def cuda_enabled() -> bool:
    import onnxruntime  # noqa: PLC0415

    built = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    if not (built and Path("/dev/nvidiactl").exists()):
        return False
    from chaos_to_model.adapters.accelerators import cuda_device  # noqa: PLC0415

    if cuda_device() is None:
        return False
    preload = getattr(onnxruntime, "preload_dlls", None)
    if callable(preload):
        preload()
    return True


def _normalized(box: Any, width: int, height: int) -> tuple[float, float, float, float]:  # noqa: ANN401
    points = np.asarray(box, dtype=float)
    left, right = float(points[:, 0].min()), float(points[:, 0].max())
    top, bottom = float(points[:, 1].min()), float(points[:, 1].max())
    left, right = max(left, 0.0) / width, min(right, width) / width
    top, bottom = max(top, 0.0) / height, min(bottom, height) / height
    return (left, 1.0 - bottom, right - left, bottom - top)


def _readings(output: TextRecOutput) -> list[tuple[str, float]]:
    pairs = zip(output.txts or (), output.scores or (), strict=True)
    return [(str(text), float(score)) for text, score in pairs]


def _primary(tag: str) -> str:
    return tag.split("-", maxsplit=1)[0].lower()
