from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import fsum, sqrt
from statistics import NormalDist

from chaos_to_model.core.model import Frozen

Z95 = NormalDist().inv_cdf(0.975)

_FAMILIES = ("qwen", "gemma", "llama", "mistral", "granite", "deepseek", "internvl", "paddleocr", "glm")


class Estimate(Frozen):
    mean: float
    low: float | None
    high: float | None
    n: int
    clusters: int

    @property
    def excludes_zero(self) -> bool:
        return self.low is not None and self.high is not None and (self.low > 0 or self.high < 0)


class MultimodalDelta(Frozen):
    acc_image: Estimate
    acc_blind: Estimate
    modality_gain: Estimate
    text_leakage: Estimate


class ArmComparison(Frozen):
    baseline: str
    candidate: str
    baseline_mean: Estimate
    candidate_mean: Estimate
    difference: Estimate


def clustered_mean(values: Sequence[float], clusters: Sequence[str]) -> Estimate:
    if not values or len(values) != len(clusters):
        raise ValueError(f"{len(values)} values for {len(clusters)} clusters")
    n = len(values)
    mean = fsum(values) / n
    sums: defaultdict[str, list[float]] = defaultdict(list)
    for value, cluster in zip(values, clusters, strict=True):
        sums[cluster].append(value - mean)
    works = len(sums)
    if works < 2:  # noqa: PLR2004
        return Estimate(mean=mean, low=None, high=None, n=n, clusters=works)
    variance = works / (works - 1) * fsum(fsum(group) ** 2 for group in sums.values()) / (n * n)
    half = Z95 * sqrt(variance)
    return Estimate(mean=mean, low=mean - half, high=mean + half, n=n, clusters=works)


def multimodal_delta(
    with_image: Sequence[float], blind: Sequence[float], clusters: Sequence[str]
) -> MultimodalDelta:
    if len(with_image) != len(blind) or len(with_image) != len(clusters):
        raise ValueError(
            f"{len(with_image)} image scores, {len(blind)} blind scores, {len(clusters)} clusters"
        )
    acc_image = clustered_mean(with_image, clusters)
    acc_blind = clustered_mean(blind, clusters)
    gain = clustered_mean([img - blk for img, blk in zip(with_image, blind, strict=True)], clusters)
    return MultimodalDelta(
        acc_image=acc_image,
        acc_blind=acc_blind,
        modality_gain=gain,
        text_leakage=acc_blind,
    )


def compare_arms(
    arms: Mapping[str, Sequence[float]], clusters: Sequence[str], *, baseline: str
) -> tuple[ArmComparison, ...]:
    if baseline not in arms:
        raise ValueError(f"baseline arm {baseline!r} is missing from {sorted(arms)}")
    base_scores = arms[baseline]
    base_mean = clustered_mean(base_scores, clusters)
    results: list[ArmComparison] = []
    for name, scores in sorted(arms.items()):
        if name == baseline:
            continue
        if len(scores) != len(base_scores):
            raise ValueError(f"arm {name!r} has {len(scores)} scores, expected {len(base_scores)}")
        results.append(
            ArmComparison(
                baseline=baseline,
                candidate=name,
                baseline_mean=base_mean,
                candidate_mean=clustered_mean(scores, clusters),
                difference=clustered_mean(
                    [b - a for a, b in zip(base_scores, scores, strict=True)], clusters
                ),
            )
        )
    return tuple(results)


def model_family(model_name: str) -> str:
    lowered = model_name.casefold()
    for family in _FAMILIES:
        if family in lowered:
            return family
    return lowered.split("/", maxsplit=1)[-1].split("-", maxsplit=1)[0]


def family_warning(student_model: str, generator_models: Sequence[str]) -> str | None:
    student_family = model_family(student_model)
    shared = sorted({model for model in generator_models if model_family(model) == student_family})
    if not shared:
        return None
    return (
        f"proxy student {student_model!r} shares model family {student_family!r} with generator(s) "
        f"{', '.join(shared)}; cross-family evaluation is recommended to avoid stylistic leakage"
    )
