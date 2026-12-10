from dataclasses import dataclass

from chaos_to_model.store.rows import PageFeatures

POINTS_PER_INCH = 72.0


@dataclass(frozen=True, slots=True)
class PageProfile:
    page_no: int
    width_pt: float
    height_pt: float
    rotation: int
    features: PageFeatures


def clipped_area(
    left: float, bottom: float, right: float, top: float, page: tuple[float, float, float, float]
) -> float:
    width = min(right, page[2]) - max(left, page[0])
    height = min(top, page[3]) - max(bottom, page[1])
    return max(width, 0.0) * max(height, 0.0)
