import pytest

from chaos_to_model.adapters.engine import LANGUAGE, OCR
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.stages.language import LanguageStage
from chaos_to_model.stages.parse import ParseStage
from chaos_to_model.stages.screen import ScreenStage
from chaos_to_model.synthesis.synthesize import SynthesizeStage


@pytest.mark.darwin
def test_macos_keys_and_lineage_are_unchanged() -> None:
    assert ScreenStage.fingerprint_keys == ("pypdfium2", "macos")
    assert ParseStage.fingerprint_keys == (
        "docling",
        "docling-core",
        "docling-ibm-models",
        "docling-parse",
        "pyobjc-framework-vision",
        "macos",
    )
    assert LanguageStage.fingerprint_keys == ("pyobjc-framework-naturallanguage", "macos")
    assert SynthesizeStage.fingerprint_keys == ("pyobjc-framework-naturallanguage", "macos", "phonenumbers")
    assert (OCR.tool, OCR.model, OCR.name) == ("macos", "apple-vision", "Apple Vision")
    assert (LANGUAGE.tool, LANGUAGE.model) == ("macos", "apple-naturallanguage")


@pytest.mark.linux
def test_linux_keys_name_the_open_engines() -> None:
    assert ScreenStage.fingerprint_keys == ("pypdfium2", "rapidocr", "torch")
    assert ParseStage.fingerprint_keys[-2:] == ("rapidocr", "torch")
    assert LanguageStage.fingerprint_keys == ("lingua-language-detector", "hanzidentifier")
    assert "macos" not in SynthesizeStage.fingerprint_keys


def test_every_engine_key_is_in_the_fingerprint_and_installed() -> None:
    fingerprint = collect_fingerprint({})
    for engine in (OCR, LANGUAGE):
        for key in (*engine.binding, *engine.keys):
            assert fingerprint[key] not in {"", "absent", "none"}, key
        assert engine.tool in fingerprint
