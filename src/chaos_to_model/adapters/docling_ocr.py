import sys
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, cast

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import OcrMacOptions, OcrMode, OcrOptions
from docling.models.base_ocr_model import BaseOcrModel
from docling.models.factories import get_ocr_factory
from docling.models.stages.ocr.ocr_mac_model import OcrMacModel
from PIL import Image
from pydantic import ConfigDict, Field

from chaos_to_model.adapters.ocr import recognize, supported_languages


class _AutoOcrOptions(OcrOptions):
    lang: list[str] = Field(default_factory=lambda: ["en-US", "es-ES", "fr-FR", "de-DE"])
    recognition: str = "accurate"
    framework: str = "vision"
    model_config = ConfigDict(extra="forbid")


class VisionAutoOcrOptions(_AutoOcrOptions):
    kind: ClassVar[str] = "c2m_vision_auto"


class RapidAutoOcrOptions(_AutoOcrOptions):
    kind: ClassVar[str] = "c2m_rapid_auto"


class OcrReader:
    def __init__(
        self,
        image: Image.Image | str,
        recognition_level: str,
        framework: str,
        language_preference: Sequence[str] | None,
    ) -> None:
        del recognition_level, framework
        self._image = image
        self._languages = language_preference

    def recognize(self) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        if isinstance(self._image, Image.Image):
            return self._read(self._image)
        with Image.open(self._image) as image:
            return self._read(image)

    def _read(self, image: Image.Image) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        return [(line.text, line.confidence, line.box) for line in recognize(image, self._languages)]


class VisionAutoOcrModel(OcrMacModel):
    def __init__(
        self,
        enabled: bool,  # noqa: FBT001
        artifacts_path: Path | None,
        options: VisionAutoOcrOptions,
        accelerator_options: AcceleratorOptions,
    ) -> None:
        super().__init__(
            enabled=enabled,
            artifacts_path=artifacts_path,
            options=cast("OcrMacOptions", options),
            accelerator_options=accelerator_options,
        )
        self.reader_RIL = OcrReader

    @classmethod
    def get_options_type(cls) -> type[VisionAutoOcrOptions]:
        return VisionAutoOcrOptions


class RapidAutoOcrModel(OcrMacModel):
    def __init__(
        self,
        enabled: bool,  # noqa: FBT001
        artifacts_path: Path | None,
        options: RapidAutoOcrOptions,
        accelerator_options: AcceleratorOptions,
    ) -> None:
        BaseOcrModel.__init__(
            self,
            enabled=enabled,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=accelerator_options,
        )
        self.options = cast("OcrMacOptions", options)
        self.scale = options.scale
        self._vision_languages: list[str] = list(supported_languages()) if enabled else []
        self._native_codes: list[str] = self.resolve_ocr_languages() if enabled else []
        self.reader_RIL = OcrReader

    @classmethod
    def get_options_type(cls) -> type[RapidAutoOcrOptions]:
        return RapidAutoOcrOptions


def ocr_options(languages: Sequence[str], *, full_page: bool, scale: float) -> OcrOptions:
    kind: type[_AutoOcrOptions] = VisionAutoOcrOptions if sys.platform == "darwin" else RapidAutoOcrOptions
    return kind(lang=list(languages), mode=OcrMode.FULL_PAGE if full_page else OcrMode.DEFAULT, scale=scale)


def register_engines() -> None:
    factory = get_ocr_factory(allow_external_plugins=False)
    for model in (VisionAutoOcrModel, RapidAutoOcrModel):
        if model.get_options_type() not in factory.classes:
            factory.register(model, "chaos_to_model", __name__)
