# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportMissingImports=false

import io
from collections.abc import Sequence

import objc
import Vision
from Foundation import NSData
from PIL import Image

from chaos_to_model.adapters.ocr import OcrLine

_ACCURATE = 0


def recognize(image: Image.Image, languages: Sequence[str] | None = None) -> list[OcrLine]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = buffer.getvalue()
    with objc.autorelease_pool():
        request = _request()
        request.setUsesLanguageCorrection_(True)
        if languages:
            request.setRecognitionLanguages_(list(languages))
        else:
            request.setAutomaticallyDetectsLanguage_(True)
        data = NSData.dataWithBytes_length_(payload, len(payload))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        succeeded, error = handler.performRequests_error_([request], None)
        if not succeeded:
            raise RuntimeError(f"Apple Vision failed: {error}")
        return [_line(observation) for observation in request.results() or ()]


def supported_languages() -> tuple[str, ...]:
    with objc.autorelease_pool():
        languages, error = _request().supportedRecognitionLanguagesAndReturnError_(None)
    if error is not None:
        raise RuntimeError(f"Apple Vision reported no languages: {error}")
    return tuple(str(language) for language in languages)


def _request() -> object:
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(_ACCURATE)
    return request


def _line(observation: object) -> OcrLine:
    candidate = observation.topCandidates_(1)[0]
    box = observation.boundingBox()
    return OcrLine(
        text=str(candidate.string()),
        confidence=float(candidate.confidence()),
        box=(float(box.origin.x), float(box.origin.y), float(box.size.width), float(box.size.height)),
    )
