import json

from chaos_to_model.adapters.geometry import POINTS_PER_INCH

OCR_SCALE = 3.0
VLM_SCALE = 2.0


def raster_dpi(scale: float) -> float:
    return scale * POINTS_PER_INCH


def page_sizes(pages_json: str | None) -> dict[int, tuple[float, float]]:
    pages: dict[str, dict[str, dict[str, float]]] = json.loads(pages_json) if pages_json else {}
    return {int(number): (page["size"]["width"], page["size"]["height"]) for number, page in pages.items()}
