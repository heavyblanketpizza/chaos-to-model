import math
import re
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self, cast

from pydantic import Field, JsonValue, ValidationError, field_validator, model_validator

from chaos_to_model.core.curation import PiiKind, SectionKind, SensitivityLevel
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.judging import Gate, model_family
from chaos_to_model.core.metadata import MetadataField
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.rights import RETIRED_STATUSES, LegalBasis, RightsPolicy, RightsStatus
from chaos_to_model.core.synthesis import (
    DialogueRoles,
    QuestionKind,
    RecipeKind,
    RephraseStyle,
    SetKind,
    SpaTemplate,
    Trainer,
)

type Unit = Annotated[float, Field(ge=0.0, le=1.0)]
type Positive = Annotated[int, Field(gt=0)]
type NonNegative = Annotated[int, Field(ge=0)]
type PositiveFloat = Annotated[float, Field(gt=0.0)]

BASE_READER = "base"
UNPINNED = "unpinned"
_LOCAL_URL = "http://127.0.0.1:8080/v1"
_SPANS_URL = "http://127.0.0.1:8005/v1"
_GENERATOR_MODEL = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
_JUDGE_MODEL = "mlx-community/Qwen4-35B-A3B-4bit"
_EMBEDDING_MODEL = "mlx-community/Qwen3-Embedding-4B-4bit-DWQ"
_EMBEDDING_REVISION = "b5d88f1fe49b50d2ac01b4692ca2d387f14f9c72"
CLASSIFIER_NAME = r"^[a-z0-9][a-z0-9._-]{0,63}$"


class IngestConfig(Frozen):
    max_file_bytes: Positive = 2_147_483_648
    follow_symlinks: bool = False
    exclude: tuple[str, ...] = ("**/.*", "**/.DS_Store")


class ProfileConfig(Frozen):
    tiny_font_pt: PositiveFloat = 2.0
    scanned_image_ratio: Unit = 0.80
    min_text_chars: Annotated[int, Field(ge=0)] = 32
    garbled_ratio: Unit = 0.05
    force_ocr_on_hidden: bool = False


class ScreenConfig(Frozen):
    sample_rate: Unit = 0.02
    seed: int = 0
    dpi: Positive = 200
    suspicious_threshold: Unit = 0.15


class ParseConfig(Frozen):
    device: Annotated[Literal["mps", "cuda", "cpu", "auto"], Field(validate_default=True)] = "auto"
    document_timeout_s: PositiveFloat = 1800.0
    ocr_languages: tuple[str, ...] = ()

    @field_validator("device")
    @classmethod
    def _platform_device(cls, device: str) -> str:
        if sys.platform == "darwin":
            return "mps" if device == "auto" else device
        return "auto" if device == "mps" else device


class EscalateConfig(Frozen):
    mode: Literal["cascade", "vlm-all"] = "cascade"
    agree_threshold: Unit = 0.80
    ocr_confidence_threshold: Unit = 0.80
    min_chars: Annotated[int, Field(ge=0)] = 16
    preference: tuple[str, ...] = ("paddleocr-vl", "glm-ocr", BASE_READER)
    concurrency: Positive = 4

    @property
    def readers(self) -> tuple[str, ...]:
        return tuple(name for name in self.preference if name != BASE_READER)


class ReaderIdentity(Frozen):
    model: str
    revision: str | None
    prompt: str
    response_format: str
    max_tokens: int
    kind: Literal["layout"] | None = Field(default=None, exclude_if=lambda value: value is None)
    dpi: int | None = Field(default=None, exclude_if=lambda value: value is None)


class ReaderConfig(Frozen):
    base_url: str
    model: str
    license: str
    kind: Literal["page", "layout"] = "page"
    prompt: str = ""
    dpi: Positive = 200
    response_format: Literal["markdown", "doctags"] = "markdown"
    max_tokens: Positive = 4096
    timeout_s: PositiveFloat = 300.0
    revision: str | None = None
    serve: tuple[str, ...] = ()
    serve_timeout_s: PositiveFloat = 900.0

    @model_validator(mode="after")
    def _page_readers_have_a_prompt(self) -> Self:
        if self.kind == "page" and not self.prompt:
            raise ValueError(
                'a page reader needs a prompt; a layout reader (kind = "layout") chooses its own'
            )
        return self

    @property
    def chat_completions_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    @property
    def pages_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/pages"

    @property
    def regions_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/regions"

    @property
    def identity(self) -> ReaderIdentity:
        read = self.model_dump(include={"model", "revision", "prompt", "response_format", "max_tokens"})
        layout = {"kind": "layout", "dpi": self.dpi} if self.kind == "layout" else {}
        return ReaderIdentity.model_validate(read | layout)


def _no_thinking() -> dict[str, JsonValue]:
    return {"chat_template_kwargs": {"enable_thinking": False}}


class ChatModelIdentity(Frozen):
    model: str
    revision: str | None
    extra: dict[str, JsonValue]


class ChatModelConfig(Frozen):
    base_url: str
    model: str
    license: str
    revision: str | None = None
    extra: dict[str, JsonValue] = Field(default_factory=_no_thinking)
    concurrency: Positive
    timeout_s: PositiveFloat

    @property
    def revision_label(self) -> str:
        return self.revision or UNPINNED

    @property
    def label(self) -> str:
        return f"{self.model}@{self.revision_label}"

    @property
    def identity(self) -> ChatModelIdentity:
        return ChatModelIdentity(model=self.model, revision=self.revision, extra=self.extra)


class CompletionIdentity(ChatModelIdentity):
    structured_output: bool


_DEFAULT_MAX_IMAGES = 8
_DEFAULT_MAX_IMAGE_PIXELS = 1_048_576


class CompletionConfig(ChatModelConfig):
    structured_output: bool = True
    family: str | None = None
    max_images: Positive = Field(
        default=_DEFAULT_MAX_IMAGES, exclude_if=lambda value: value == _DEFAULT_MAX_IMAGES
    )
    max_image_pixels: Positive = Field(
        default=_DEFAULT_MAX_IMAGE_PIXELS, exclude_if=lambda value: value == _DEFAULT_MAX_IMAGE_PIXELS
    )

    @property
    def model_family(self) -> str | None:
        return self.family or model_family(self.model)

    @property
    def identity(self) -> CompletionIdentity:
        identity = self.model_dump(include=set(CompletionIdentity.model_fields))
        return CompletionIdentity.model_validate(identity)


_SERVE_TIMEOUT_S = 900.0


class ServedConfig(CompletionConfig):
    serve: tuple[str, ...] = Field(default=(), exclude_if=lambda serve: not serve)
    serve_timeout_s: PositiveFloat = Field(
        default=_SERVE_TIMEOUT_S, exclude_if=lambda timeout: timeout == _SERVE_TIMEOUT_S
    )


_FIGURE_READER = "paddleocr-vl"


def _no_thinking_anywhere() -> dict[str, JsonValue]:
    return {"enable_thinking": False, **_no_thinking()}


class DescriberConfig(ServedConfig):
    base_url: str = "http://127.0.0.1:8003/v1"
    model: str = _JUDGE_MODEL
    license: str = "Apache-2.0"
    extra: dict[str, JsonValue] = Field(default_factory=_no_thinking_anywhere)
    concurrency: Positive = 1
    timeout_s: PositiveFloat = 300.0
    max_tokens: Positive = 512


class AssetsConfig(Frozen):
    enabled: bool = True
    dpi: Positive = 200
    chart_dpi: Positive = 300
    min_side: Positive = 64
    min_pixels: Positive = 4096
    max_side: Positive = 1536
    page_max_side: Positive = 1536
    pad_ratio: Unit = 0.015
    max_aspect_ratio: PositiveFloat = 20.0
    format: Literal["png", "webp"] = "png"
    include_pages: bool = True
    include_tables: bool = True
    include_formulas: bool = True
    detect_vectors: bool = True


class FiguresConfig(Frozen):
    enabled: bool = False
    reader: str = _FIGURE_READER
    dpi: Positive = 200
    min_share: Unit = 0.01
    min_pixels: Positive = 4096
    max_side: Positive = 1536
    page_ink: Unit = 0.5
    describer: DescriberConfig = DescriberConfig()


class ComposeConfig(Frozen):
    chunk_chars: Positive = 1500
    max_chunk_chars: Positive = 4000

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.max_chunk_chars < self.chunk_chars:
            raise ValueError(
                f"max_chunk_chars ({self.max_chunk_chars}) must be at least chunk_chars ({self.chunk_chars})"
            )
        return self


class LanguageConfig(Frozen):
    min_chars: NonNegative = 20
    min_confidence: Unit = 0.5


class PiiConfig(Frozen):
    phone_regions: tuple[str, ...] = ("US", "GB", "KR", "JP", "CN", "DE", "FR")
    personal_contact_density: Annotated[float, Field(ge=0.0)] = 0.5


class QualityLabelConfig(Frozen):
    chunks: Positive = 100_000
    min_chars: Positive = 200
    seed: int = 0
    max_tokens: Positive = 256


class QualityConfig(Frozen):
    classifier: Annotated[str, Field(pattern=CLASSIFIER_NAME)] | None = None
    label: QualityLabelConfig = QualityLabelConfig()


class SketchConfig(Frozen):
    shingle_chars: Positive = 5
    permutations: Positive = 128
    seed: int = 0


class CatalogConfig(Frozen): ...


_SPLIT_NAME = re.compile(r"[a-z][a-z0-9_]*")
_PROFILE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _default_splits() -> dict[str, float]:
    return {"train": 0.98, "validation": 0.01, "test": 0.01}


class ClusterConfig(Frozen):
    near_threshold: Unit = 0.8
    split_seed: int = 0
    splits: dict[str, float] = Field(default_factory=_default_splits)

    @field_validator("splits")
    @classmethod
    def _proportions(cls, splits: dict[str, float]) -> dict[str, float]:
        bad = [name for name in splits if not _SPLIT_NAME.fullmatch(name)]
        if bad:
            raise ValueError(f"split names must match [a-z][a-z0-9_]*, got {bad}")
        if not splits or any(not 0.0 < share <= 1.0 for share in splits.values()):
            raise ValueError("every split needs a share in (0, 1]")
        if not math.isclose(sum(splits.values()), 1.0, abs_tol=1e-9):
            raise ValueError(f"split ratios must sum to 1, got {sum(splits.values())}")
        return splits

    @property
    def ordered_splits(self) -> tuple[tuple[str, float], ...]:
        return tuple(sorted(self.splits.items()))


class GeneratorConfig(ServedConfig):
    base_url: str = _LOCAL_URL
    model: str = _GENERATOR_MODEL
    license: str = "Apache-2.0"
    concurrency: Positive = 4
    timeout_s: PositiveFloat = 600.0
    usd_per_hour: PositiveFloat | None = None


type GeneratorRole = Literal["bulk", "deep"]


class GeneratorsConfig(Frozen):
    bulk: GeneratorConfig | None = None
    deep: GeneratorConfig | None = None


class SynthesisConfig(Frozen):
    context_chars: Positive = 3000
    min_context_chars: Positive = 400
    context_images: Positive = Field(
        default=_DEFAULT_MAX_IMAGES, exclude_if=lambda value: value == _DEFAULT_MAX_IMAGES
    )

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.min_context_chars > self.context_chars:
            raise ValueError(
                f"min_context_chars ({self.min_context_chars}) must be at most "
                f"context_chars ({self.context_chars})"
            )
        return self


type Temperature = Annotated[float, Field(ge=0.0, le=2.0)]


_DEFAULT_SOURCE = "research"


class RecipeConfig(Frozen):
    source: str = _DEFAULT_SOURCE
    share: Unit
    samples: Positive
    seed: int = 0
    temperature: Temperature
    max_tokens: Positive
    generator: GeneratorRole = "bulk"


class RephraseRecipe(RecipeConfig):
    kind: Literal["rephrase"] = "rephrase"
    share: Unit = 0.02
    samples: Positive = 1
    temperature: Temperature = 0.8
    max_tokens: Positive = 4096
    styles: Annotated[tuple[RephraseStyle, ...], Field(min_length=1)] = tuple(RephraseStyle)
    max_copy: Unit = 0.5


class EntiGraphRecipe(RecipeConfig):
    kind: Literal["entigraph"] = "entigraph"
    share: Unit = 1.0
    samples: Positive = 3
    temperature: Temperature = 0.8
    max_tokens: Positive = 1024
    max_entities: Annotated[int, Field(ge=2)] = 12
    max_copy: Unit = 0.5


class QaRecipe(RecipeConfig):
    kind: Literal["qa"] = "qa"
    share: Unit = 1.0
    samples: Positive = 8
    temperature: Temperature = 0.7
    max_tokens: Positive = 768
    kinds: Annotated[tuple[QuestionKind, ...], Field(min_length=1)] = tuple(QuestionKind)
    rationale: bool = False


QUESTIONS = "questions"


def questions_recipe(profile: str) -> str:
    return f"{QUESTIONS}.{profile}"


class QuestionsConfig(Frozen):
    writer: Literal["judge"] | GeneratorConfig = "judge"
    splits: Annotated[tuple[str, ...], Field(min_length=1)] = ("validation", "test")
    samples: Positive = 8
    kinds: Annotated[tuple[QuestionKind, ...], Field(min_length=1)] = tuple(QuestionKind)
    temperature: Temperature = 0.7
    max_tokens: Positive = 768
    seed: int = 0

    def recipe(self, profile: str) -> QaRecipe:
        asked = self.model_dump(include={"samples", "seed", "temperature", "max_tokens", "kinds"})
        return QaRecipe.model_validate({"source": profile, "share": 1.0, **asked})


class SpaRecipe(RecipeConfig):
    kind: Literal["spa"] = "spa"
    share: Unit = 1.0
    samples: Positive = 7
    rounds: Positive = 1
    temperature: Temperature = 0.8
    max_tokens: Positive = 4096
    templates: Annotated[tuple[SpaTemplate, ...], Field(min_length=1)] = tuple(SpaTemplate)
    max_copy: Unit = 0.5


class FocalRecipe(RecipeConfig):
    kind: Literal["focal"] = "focal"
    share: Unit = 1.0
    samples: Positive = 6
    n_questions: Positive = 6
    temperature: Temperature = 0.7
    max_tokens: Positive = 4096
    max_copy: Unit = 0.5

    @model_validator(mode="after")
    def _enough_questions(self) -> Self:
        if self.samples > self.n_questions:
            raise ValueError(
                f"samples ({self.samples}) must be at most n_questions ({self.n_questions}): a rewrite "
                "needs a question"
            )
        return self


class DialogueRecipe(RecipeConfig):
    kind: Literal["dialogue"] = "dialogue"
    share: Unit = 1.0
    samples: Positive = 2
    temperature: Temperature = 0.8
    max_tokens: Positive = 4096
    generator: GeneratorRole = "deep"
    roles: Annotated[tuple[DialogueRoles, ...], Field(min_length=1)] = tuple(DialogueRoles)
    min_turns: Positive = 8
    max_copy: Unit = 0.5


class SolveRecipe(RecipeConfig):
    kind: Literal["solve"] = "solve"
    share: Unit = 1.0
    samples: Positive = 1
    temperature: Temperature = 0.7
    max_tokens: Positive = 2048
    generator: GeneratorRole = "deep"


class BridgeRecipe(RecipeConfig):
    kind: Literal["bridge"] = "bridge"
    share: Unit = 1.0
    samples: Positive = 2
    temperature: Temperature = 0.7
    max_tokens: Positive = 2048
    generator: GeneratorRole = "deep"
    cross_work: bool = True
    max_entities: Annotated[int, Field(ge=1)] = 12


class InterleavedQaRecipe(RecipeConfig):
    kind: Literal["interleaved_qa"] = "interleaved_qa"
    share: Unit = 1.0
    samples: Positive = 2
    temperature: Temperature = 0.7
    max_tokens: Positive = 2048
    generator: GeneratorRole = "deep"


class CrossModalBridgeRecipe(RecipeConfig):
    kind: Literal["cross_modal_bridge"] = "cross_modal_bridge"
    share: Unit = 1.0
    samples: Positive = 2
    temperature: Temperature = 0.7
    max_tokens: Positive = 2048
    generator: GeneratorRole = "deep"


class VisualSolveRecipe(RecipeConfig):
    kind: Literal["visual_solve"] = "visual_solve"
    share: Unit = 1.0
    samples: Positive = 1
    temperature: Temperature = 0.7
    max_tokens: Positive = 2048
    generator: GeneratorRole = "deep"


class FigureToCodeRecipe(RecipeConfig):
    kind: Literal["figure_to_code"] = "figure_to_code"
    share: Unit = 1.0
    samples: Positive = 1
    temperature: Temperature = 0.2
    max_tokens: Positive = 4096
    generator: GeneratorRole = "deep"


class VisualGroundRecipe(RecipeConfig):
    kind: Literal["visual_ground"] = "visual_ground"
    share: Unit = 1.0
    samples: Positive = 2
    temperature: Temperature = 0.3
    max_tokens: Positive = 1024
    generator: GeneratorRole = "deep"


class ContrastiveAbstainRecipe(RecipeConfig):
    kind: Literal["contrastive_abstain"] = "contrastive_abstain"
    share: Unit = 1.0
    samples: Positive = 1
    temperature: Temperature = 0.7
    max_tokens: Positive = 2048
    generator: GeneratorRole = "deep"


type Recipe = Annotated[
    RephraseRecipe
    | EntiGraphRecipe
    | QaRecipe
    | SpaRecipe
    | FocalRecipe
    | DialogueRecipe
    | SolveRecipe
    | BridgeRecipe
    | InterleavedQaRecipe
    | CrossModalBridgeRecipe
    | VisualSolveRecipe
    | FigureToCodeRecipe
    | VisualGroundRecipe
    | ContrastiveAbstainRecipe,
    Field(discriminator="kind"),
]


def _default_recipes() -> dict[str, Recipe]:
    return {
        "qa": QaRecipe(),
        "spa": SpaRecipe(),
        "focal": FocalRecipe(),
        "dialogue": DialogueRecipe(),
        "bridge": BridgeRecipe(),
        "solve": SolveRecipe(),
        "entigraph": EntiGraphRecipe(),
    }


class JudgeConfig(ServedConfig):
    base_url: str = _LOCAL_URL
    model: str = _JUDGE_MODEL
    license: str = "Apache-2.0"
    concurrency: Positive = 4
    timeout_s: PositiveFloat = 300.0
    max_tokens: Positive = 512
    min_labels: Positive = 200
    min_kappa: Annotated[float, Field(gt=0.0, le=1.0)] = 0.6
    min_ac1: Annotated[float, Field(gt=0.0, le=1.0)] = 0.7
    per_language_labels: Positive = 50
    min_specificity: Annotated[float, Field(ge=0.0, le=1.0)] = 0.7
    min_negatives: NonNegative = 20
    max_position_bias: Annotated[float, Field(ge=0.0, le=0.5)] = 0.1

    @property
    def gate(self) -> Gate:
        return Gate.model_validate(self.model_dump(include=set(Gate.model_fields)))


type SpanLanguage = Literal["en", "de", "fr", "es", "it", "pl", "hu", "zh-Hans", "zh-Hant"]


class SecondOpinionConfig(Frozen):
    model: str = "vectara/hallucination_evaluation_model"
    revision: str = "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"
    license: str = "Apache-2.0"
    threshold: Unit = 0.5
    languages: tuple[SpanLanguage, ...] = ("en",)

    @property
    def label(self) -> str:
        return f"{self.model}@{self.revision}"

    @property
    def identity(self) -> CompletionIdentity:
        return CompletionIdentity(model=self.model, revision=self.revision, extra={}, structured_output=False)


class SpansConfig(CompletionConfig):
    enabled: bool = False
    base_url: str = _SPANS_URL
    model: str = "KRLabsOrg/lettucedect-v2-qwen-2b"
    license: str = "Apache-2.0"
    extra: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    concurrency: Positive = 4
    timeout_s: PositiveFloat = 120.0
    max_tokens: Positive = 512
    languages: Annotated[tuple[SpanLanguage, ...], Field(min_length=1)] = (
        "en",
        "de",
        "fr",
        "es",
        "it",
        "pl",
        "zh-Hans",
    )
    second_opinion: SecondOpinionConfig | None = None


type VetCheck = Literal[
    "answerable_without", "necessary", "visual_necessary", "prose_necessary", "difficulty_band"
]


class EmbeddingScreenConfig(Frozen):
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8004/v1"
    model: str = _EMBEDDING_MODEL
    revision: str | None = None
    license: str = "Apache-2.0"
    threshold: Annotated[float, Field(gt=0.0, le=1.0)] = 0.85
    batch: Positive = 32
    timeout_s: PositiveFloat = 300.0

    @model_validator(mode="before")
    @classmethod
    def _calibrated_snapshot(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        raw = cast("dict[str, object]", data)
        if "revision" in raw or raw.get("model", _EMBEDDING_MODEL) != _EMBEDDING_MODEL:
            return raw
        return {**raw, "revision": _EMBEDDING_REVISION}

    @property
    def label(self) -> str:
        return f"{self.model}@{self.revision or UNPINNED}"


class DecontaminationConfig(Frozen):
    benchmarks: tuple[str, ...] = ()
    embedding: EmbeddingScreenConfig = EmbeddingScreenConfig()


class VetConfig(Frozen):
    checks: Annotated[tuple[VetCheck, ...], Field(min_length=1)] = ("answerable_without", "necessary")
    max_tokens: Positive = 64


class ProxyConfig(Frozen):
    model: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    license: str = "Apache-2.0"
    revision: str | None = None
    iters: NonNegative = 300
    epochs: PositiveFloat | None = None
    batch_size: Positive = 4
    learning_rate: PositiveFloat = 1e-5
    num_layers: Annotated[int, Field(ge=-1)] = 16
    max_seq_length: Positive = 4096
    seed: NonNegative = 0
    max_tokens: Positive = 64


class DescribeWebConfig(Frozen):
    search: Literal["searxng", "off"] = "searxng"
    searxng_url: str = "http://127.0.0.1:8888"
    max_searches: NonNegative = 6
    max_fetches: NonNegative = 8
    sensitivity: tuple[SensitivityLevel, ...] = (SensitivityLevel.PUBLIC,)


class DescribeConfig(ChatModelConfig):
    base_url: str = _LOCAL_URL
    model: str = _GENERATOR_MODEL
    license: str = "Apache-2.0"
    concurrency: Positive = 1
    timeout_s: PositiveFloat = 300.0
    require: tuple[MetadataField, ...] = (MetadataField.TITLE, MetadataField.CREATORS, MetadataField.ISSUED)
    max_turns: Positive = 12
    max_tokens: Positive = 1536
    page_chars: Annotated[int, Field(ge=500)] = 2000
    context_tokens: Positive = 32768
    guidelines: str = ""
    web: DescribeWebConfig = DescribeWebConfig()


class SigningConfig(Frozen):
    key: str = "~/.config/chaos-to-model/signing-key.pem"

    @property
    def path(self) -> Path:
        return Path(self.key).expanduser()


type Rights = Annotated[tuple[LegalBasis, ...], Field(min_length=1)]
type Levels = Annotated[tuple[SensitivityLevel, ...], Field(min_length=1)]


type TokenizerName = Literal["o200k_base", "cl100k_base"]


class ExportProfile(Frozen):
    rights: Rights = (RightsStatus.PUBLIC_DOMAIN, RightsStatus.OPEN_LICENSE)
    sensitivity: Levels = (SensitivityLevel.PUBLIC,)
    honor_optouts: bool = True
    languages: tuple[str, ...] = ()
    unit: Literal["document", "section"] = "document"
    drop_sections: tuple[SectionKind, ...] = (SectionKind.FRONT, SectionKind.TOC, SectionKind.INDEX)
    drop_labels: tuple[str, ...] = ("document_index",)
    boilerplate_works: NonNegative = 3
    boilerplate_min_chars: NonNegative = 40
    redact: tuple[PiiKind, ...] = tuple(PiiKind)
    unresolved_pages: Literal["exclude", "include"] = "exclude"
    min_chars: NonNegative = 200
    min_letter_ratio: Unit | None = None
    max_replacement_ratio: Unit | None = None
    max_repetition: Unit | None = None
    tokenizer: TokenizerName = "o200k_base"
    tokens: bool = False
    sign: bool = True
    shard_rows: Positive = 50_000
    shard_bytes: Annotated[int, Field(ge=64 << 20)] = 512 << 20
    recipes: tuple[str, ...] = ()
    max_synthetic_share: Unit = 0.5
    sets: tuple[SetKind, ...] = tuple(SetKind)
    abstain_share: Unit = 0.2
    trainer: Trainer = "trl"
    sft_abstain: bool = False
    rationale: Literal["inline", "none"] = "none"
    judge: bool = Field(default=True, exclude_if=lambda judge: judge)
    questions: QuestionsConfig | None = None
    control_work: str | None = None

    @model_validator(mode="after")
    def _control(self) -> Self:
        if self.control_work is None:
            return self
        if self.questions is None:
            raise ValueError(
                "a control profile exports its work's questions from a second writer: "
                "give it a questions table"
            )
        if self.recipes:
            raise ValueError(
                f"a control profile synthesizes nothing from its work, but lists recipes {list(self.recipes)}"
            )
        return self

    @field_validator("rights", mode="before")
    @classmethod
    def _without_retired(cls, rights: object) -> object:
        if not isinstance(rights, list | tuple):
            return rights
        listed = cast("list[object]", rights)
        return (
            [status for status in listed if status not in RETIRED_STATUSES] if "unknown" in listed else listed
        )

    @property
    def view(self) -> "ViewPolicy":
        policy = self.model_dump(include=set(ViewPolicy.model_fields))
        for listed in ("drop_sections", "drop_labels", "redact"):
            policy[listed] = sorted(set(policy[listed]))
        return ViewPolicy.model_validate(policy)


class ViewPolicy(Frozen):
    drop_sections: tuple[SectionKind, ...]
    drop_labels: tuple[str, ...]
    boilerplate_works: NonNegative
    boilerplate_min_chars: NonNegative
    redact: tuple[PiiKind, ...]
    unresolved_pages: Literal["exclude", "include"]
    min_letter_ratio: Unit | None
    max_replacement_ratio: Unit | None
    max_repetition: Unit | None


_BUILT_IN_READS: dict[str, tuple[str, ...]] = {"quick": ("research",)}


def _default_exports() -> dict[str, ExportProfile]:
    research = ExportProfile(
        rights=tuple(RightsStatus),
        sensitivity=(SensitivityLevel.PUBLIC, SensitivityLevel.PERSONAL),
        recipes=("qa", "spa", "focal", "dialogue", "bridge", "solve", "entigraph"),
    )
    return {
        "public": ExportProfile(),
        "research": research,
        "quick": research.model_copy(update={"judge": False}),
    }


class RunnerConfig(Frozen):
    commit_every_units: Positive = 64
    commit_every_seconds: PositiveFloat = 30.0
    circuit_breaker: Positive = 5


def _default_sandbox_enabled() -> bool:
    return sys.platform == "darwin"


class SandboxConfig(Frozen):
    enabled: bool = Field(default_factory=_default_sandbox_enabled)
    unit_timeout_s: PositiveFloat = 3600.0


class PolicyConfig(Frozen):
    allowed_model_licenses: tuple[str, ...] = ("Apache-2.0", "MIT")


def _default_readers() -> dict[str, ReaderConfig]:
    return {
        "paddleocr-vl": ReaderConfig(
            kind="layout",
            base_url="http://127.0.0.1:8002/v1",
            model="PaddlePaddle/PaddleOCR-VL-1.8",
            license="Apache-2.0",
        ),
        "glm-ocr": ReaderConfig(
            base_url="http://127.0.0.1:8001/v1",
            model="mlx-community/GLM-OCR-bf16",
            prompt="Text Recognition:",
            license="MIT",
        ),
    }


def _kinds_from_names(raw: dict[str, object]) -> dict[str, object]:
    recipes = raw.get("recipes")
    if not isinstance(recipes, dict):
        return raw
    named: dict[str, object] = {}
    for name, entry in cast("dict[str, object]", recipes).items():
        fills = isinstance(entry, dict) and name in RecipeKind
        named[name] = {"kind": name, **cast("dict[str, object]", entry)} if fills else entry
    return {**raw, "recipes": named}


def _recipes_by_source(raw: dict[str, object]) -> dict[str, object]:
    exports, recipes = raw.get("exports"), raw.get("recipes")
    built_in = exports is None and isinstance(recipes, dict)
    if built_in:
        exports = {
            name: profile.model_dump(mode="json", exclude={"recipes"})
            for name, profile in _default_exports().items()
        }
    if not isinstance(exports, dict):
        return raw
    sources: dict[str, object] = (
        {
            name: cast("dict[str, object]", entry).get("source", _DEFAULT_SOURCE)
            for name, entry in cast("dict[str, object]", recipes).items()
            if isinstance(entry, dict)
        }
        if isinstance(recipes, dict)
        else {name: recipe.source for name, recipe in _default_recipes().items()}
    )
    filled: dict[str, object] = {}
    for name, table in cast("dict[str, object]", exports).items():
        reads = (name, *_BUILT_IN_READS.get(name, ())) if built_in else (name,)
        reading = [recipe for recipe, source in sources.items() if source in reads]
        filled[name] = (
            {"recipes": reading, **cast("dict[str, object]", table)} if isinstance(table, dict) else table
        )
    return {**raw, "exports": filled}


def _generator_roles_inherit(raw: dict[str, object]) -> dict[str, object]:
    base, roles = raw.get("generator"), raw.get("generators")
    if not isinstance(base, dict) or not isinstance(roles, dict):
        return raw
    base_map = cast("dict[str, object]", base)
    inherited = {key: base_map[key] for key in ("model", "license", "family") if key in base_map}
    filled: dict[str, object] = {
        role: {**inherited, **cast("dict[str, object]", entry)}
        if isinstance(entry, dict) and "model" not in entry
        else entry
        for role, entry in cast("dict[str, object]", roles).items()
    }
    return {**raw, "generators": filled}


def _figures_of_an_earlier_file(raw: dict[str, object]) -> dict[str, object]:
    figures, readers = raw.get("figures"), raw.get("readers")
    if not isinstance(readers, dict):
        return raw
    if figures is None:
        return {**raw, "figures": {"enabled": False}}
    if not isinstance(figures, dict) or "reader" in figures:
        return raw
    reader = cast("dict[str, object]", readers).get(_FIGURE_READER)
    kind = reader.kind if isinstance(reader, ReaderConfig) else None
    if isinstance(reader, dict):
        kind = cast("dict[str, object]", reader).get("kind", "page")
    if kind == "layout":
        return raw
    return {**raw, "figures": {**cast("dict[str, object]", figures), "reader": ""}}


class WorkspaceConfig(Frozen):
    inbox: str = "raw"
    ingest: IngestConfig = IngestConfig()
    rights: RightsPolicy = RightsPolicy()
    profile: ProfileConfig = ProfileConfig()
    screen: ScreenConfig = ScreenConfig()
    parse: ParseConfig = Field(default_factory=ParseConfig)
    escalate: EscalateConfig = EscalateConfig()
    readers: dict[str, ReaderConfig] = Field(default_factory=_default_readers)
    assets: AssetsConfig = AssetsConfig()
    figures: FiguresConfig = FiguresConfig()
    runner: RunnerConfig = RunnerConfig()
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    policy: PolicyConfig = PolicyConfig()
    compose: ComposeConfig = ComposeConfig()
    language: LanguageConfig = LanguageConfig()
    pii: PiiConfig = PiiConfig()
    quality: QualityConfig = QualityConfig()
    sketch: SketchConfig = SketchConfig()
    catalog: CatalogConfig = CatalogConfig()
    cluster: ClusterConfig = ClusterConfig()
    signing: SigningConfig = SigningConfig()
    generator: GeneratorConfig = GeneratorConfig()
    generators: GeneratorsConfig = GeneratorsConfig()
    synthesis: SynthesisConfig = SynthesisConfig()
    recipes: dict[str, Recipe] = Field(default_factory=_default_recipes)
    judge: JudgeConfig = JudgeConfig()
    spans: SpansConfig = SpansConfig()
    vet: VetConfig = VetConfig()
    decontamination: DecontaminationConfig = DecontaminationConfig()
    proxy: ProxyConfig = ProxyConfig()
    describe: DescribeConfig = DescribeConfig()
    exports: dict[str, ExportProfile] = Field(default_factory=_default_exports)

    @field_validator("exports")
    @classmethod
    def _profile_names(cls, exports: dict[str, ExportProfile]) -> dict[str, ExportProfile]:
        bad = [name for name in exports if not _PROFILE_NAME.fullmatch(name)]
        if bad:
            raise ValueError(
                f"export profile names become directory names; use [a-z0-9][a-z0-9_-]*, got {bad}"
            )
        return exports

    @model_validator(mode="before")
    @classmethod
    def _of_an_earlier_file(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        raw = cast("dict[str, object]", data)
        for migrate in (
            _kinds_from_names,
            _recipes_by_source,
            _generator_roles_inherit,
            _figures_of_an_earlier_file,
        ):
            raw = migrate(raw)
        return {key: value for key, value in raw.items() if key != "metadata_agent"}

    @field_validator("recipes")
    @classmethod
    def _recipe_names(cls, recipes: dict[str, Recipe]) -> dict[str, Recipe]:
        bad = [name for name in recipes if not _PROFILE_NAME.fullmatch(name)]
        if bad:
            raise ValueError(f"recipe names become keys; use [a-z0-9][a-z0-9_-]*, got {bad}")
        return recipes

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        preference = self.escalate.preference
        if len(set(preference)) != len(preference):
            raise ValueError(f"escalate.preference names must be unique, got {list(preference)}")
        if not self.escalate.readers:
            raise ValueError("escalate.preference must name at least one reader")
        unknown = [name for name in self.escalate.readers if name not in self.readers]
        if unknown:
            raise ValueError(f"escalate.preference names readers not in [readers]: {unknown}")
        for name in self.escalate.readers:
            self._licensed(f"reader {name!r}", self.readers[name].license)
        self._figures_reader_usable()
        models = (
            ("the generator", self.generator.license),
            *((f"the {role} generator", model.license) for role, model in self.generator_roles.items()),
            ("the judge", self.judge.license),
            ("the describe model", self.describe.license),
            ("the figures describer", self.figures.describer.license),
            ("the student", self.proxy.license),
            ("the span checker", self.spans.license),
            ("the embedding model", self.decontamination.embedding.license),
            *(
                (("the span checker's second opinion", opinion.license),)
                if (opinion := self.spans.second_opinion) is not None
                else ()
            ),
        )
        for who, license_ in models:
            self._licensed(who, license_)
        self._question_writers_usable()
        return self

    def _licensed(self, who: str, license_: str) -> None:
        if license_ not in self.policy.allowed_model_licenses:
            raise ValueError(
                f"{who} has license {license_!r}, outside "
                f"policy.allowed_model_licenses {list(self.policy.allowed_model_licenses)}"
            )

    def _question_writers_usable(self) -> None:
        families = {self.generator_for(role).model_family for role in ("bulk", "deep")}
        controls: dict[str, str] = {}
        for name, profile in self.exports.items():
            if profile.control_work is not None:
                if profile.control_work in controls:
                    raise ValueError(
                        f"profiles {controls[profile.control_work]!r} and {name!r} name the same control work"
                    )
                controls[profile.control_work] = name
            if profile.questions is None:
                continue
            unknown = sorted(set(profile.questions.splits) - set(self.cluster.splits))
            if unknown:
                raise ValueError(
                    f"profile {name!r}'s questions ask of splits {unknown}, "
                    "which [cluster] splits does not define"
                )
            writer = self.question_writer(name)
            if writer.model_family is not None and writer.model_family in families:
                raise ValueError(
                    f"profile {name!r}'s question writer {writer.model!r} is of the {writer.model_family} "
                    "family, as a generator is: a second question source must be of another family; name "
                    "another model, or set its family"
                )
            self._licensed(f"profile {name!r}'s question writer", writer.license)

    def question_writer(self, profile: str) -> GeneratorConfig:
        questions = self.exports[profile].questions
        if questions is None:
            raise KeyError(profile)
        if isinstance(questions.writer, GeneratorConfig):
            return questions.writer
        judge = self.judge.model_dump(include=set(GeneratorConfig.model_fields))
        return GeneratorConfig.model_validate(judge)

    @property
    def control_works(self) -> dict[str, str]:
        return {
            profile.control_work: name
            for name, profile in self.exports.items()
            if profile.control_work is not None
        }

    @property
    def generator_roles(self) -> dict[GeneratorRole, GeneratorConfig]:
        named: tuple[tuple[GeneratorRole, GeneratorConfig | None], ...] = (
            ("bulk", self.generators.bulk),
            ("deep", self.generators.deep),
        )
        return {role: model for role, model in named if model is not None}

    def validate_judge_family(self) -> None:
        writes = self.generators.deep is not None or any(
            recipe.generator == "deep" for recipe in self.recipes.values()
        )
        deep, judge = self.generator_for("deep").model_family, self.judge.model_family
        if writes and deep is not None and deep == judge:
            raise ConfigError(
                f"the judge {self.judge.model!r} is of the {judge} family, as the deep generator "
                f"{self.generator_for('deep').model!r} is: a judge prefers its own family's writing; "
                "name a judge of another family, or set its family"
            )

    @property
    def generator_licenses(self) -> dict[str, str]:
        return {model.label: model.license for model in (self.generator, *self.generator_roles.values())}

    def generator_for(self, role: GeneratorRole) -> GeneratorConfig:
        return self.generator_roles.get(role, self.generator)

    def _figures_reader_usable(self) -> None:
        name = self.figures.reader
        if not self.figures.enabled or not name:
            return
        reader = self.readers.get(name)
        if reader is None:
            raise ValueError(f"figures.reader names {name!r}, which is not in [readers]")
        if reader.kind != "layout":
            raise ValueError(
                f'figures.reader names {name!r}, which is not a layout reader (kind = "layout"): only a '
                "layout reader reads a region of a page"
            )
        self._licensed(f"reader {name!r}", reader.license)

    @model_validator(mode="after")
    def _synthesis_sources(self) -> Self:
        for recipe_name, recipe in self.recipes.items():
            source = self.exports.get(recipe.source)
            if source is not None and source.control_work is not None:
                raise ValueError(
                    f"recipe {recipe_name!r} reads control profile {recipe.source!r}: nothing is synthesized "
                    "from a control work"
                )
        for name, profile in self.exports.items():
            unknown = [recipe for recipe in profile.recipes if recipe not in self.recipes]
            if unknown:
                raise ValueError(f"profile {name!r} lists recipes not in [recipes]: {unknown}")
            for recipe in profile.recipes:
                view, read = profile.view, self.source_profile(recipe).view
                differ = sorted(
                    key for key in ViewPolicy.model_fields if getattr(view, key) != getattr(read, key)
                )
                if differ:
                    raise ValueError(
                        f"profile {name!r} lists recipe {recipe!r}, which reads profile "
                        f"{self.recipes[recipe].source!r}, whose view differs in {differ}: its passages "
                        f"would not be the text {name!r} exports"
                    )
        return self

    @property
    def unlisted_recipes(self) -> tuple[str, ...]:
        listed = {recipe for profile in self.exports.values() for recipe in profile.recipes}
        return tuple(sorted(set(self.recipes) - listed))

    def source_profile(self, recipe: str) -> ExportProfile:
        source = self.recipes[recipe].source
        if source not in self.exports:
            raise ValueError(f"recipe {recipe!r} reads profile {source!r}, which [exports] does not define")
        return self.exports[source]


OVERLAYS: dict[str, str] = {"linux": "c2m.linux.toml"}


def load_config(path: Path, platform: str | None = None) -> WorkspaceConfig:
    target = sys.platform if platform is None else platform
    data, source = _read_toml(path), str(path)
    overlay = path.with_name(OVERLAYS[target]) if target in OVERLAYS else None
    if overlay is not None and overlay.is_file():
        data, source = _merge_overlay(data, _read_toml(overlay)), f"{path} with {overlay.name}"
    try:
        return WorkspaceConfig.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or '<root>'}: "
            f"{issue['msg'].removeprefix('Value error, ')}"
            for issue in error.errors()
        )
        raise ConfigError(f"{source}: {problems}") from None


def _merge_overlay(base: Mapping[str, object], overlay: Mapping[str, object]) -> dict[str, object]:
    result = _merged_clearing_revision(base, overlay)
    overlay_readers = overlay.get("readers")
    if not isinstance(overlay_readers, dict):
        return result
    defaults = {name: reader.model_dump(mode="json") for name, reader in _default_readers().items()}
    base_readers = base.get("readers")
    starting = (
        dict(cast("dict[str, object]", base_readers)) if isinstance(base_readers, dict) else dict(defaults)
    )
    merged_readers = dict(starting)
    for name, entry in cast("dict[str, object]", overlay_readers).items():
        if isinstance(entry, dict):
            under = merged_readers.get(name)
            if not isinstance(under, dict) and name in defaults:
                under = defaults[name]
            merged_readers[name] = (
                _merged_clearing_revision(cast("dict[str, object]", under), cast("dict[str, object]", entry))
                if isinstance(under, dict)
                else entry
            )
        else:
            merged_readers[name] = entry
    result["readers"] = merged_readers
    return result


def _merged_clearing_revision(base: Mapping[str, object], overlay: Mapping[str, object]) -> dict[str, object]:
    result = dict(base)
    for key, value in overlay.items():
        under = result.get(key)
        if isinstance(under, dict) and isinstance(value, dict):
            result[key] = _merged_clearing_revision(
                cast("dict[str, object]", under), cast("dict[str, object]", value)
            )
        else:
            result[key] = value
    if (
        "model" in overlay
        and "revision" not in overlay
        and "revision" in result
        and overlay["model"] != base.get("model")
    ):
        result.pop("revision", None)
    return result


def merged(base: Mapping[str, object], overlay: Mapping[str, object]) -> dict[str, object]:
    result = dict(base)
    for key, value in overlay.items():
        under = result.get(key)
        if isinstance(under, dict) and isinstance(value, dict):
            result[key] = merged(cast("dict[str, object]", under), cast("dict[str, object]", value))
        else:
            result[key] = value
    return result


def _read_toml(path: Path) -> dict[str, object]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"no configuration at {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from None


def default_config_toml(platform: str | None = None) -> str:
    target = sys.platform if platform is None else platform
    sandbox_enabled = "true " if target == "darwin" else "false"
    return f"""\
# chaos-to-model workspace configuration. Every key shown is the default; delete any you do not change.

inbox = "raw"                        # put documents here; `c2m run` ingests them. Or an absolute or ~ path.

[ingest]
max_file_bytes = 2_147_483_648       # larger files are quarantined as too_large
follow_symlinks = false
exclude = ["**/.*", "**/.DS_Store"]  # glob patterns, relative to each ingested root

[rights]
require_evidence = true              # any status but "unknown" needs evidence

[profile]
tiny_font_pt = 2.0                   # text smaller than this is a hidden-text signal
scanned_image_ratio = 0.8            # image coverage above which a page with little text is a scan
min_text_chars = 32
garbled_ratio = 0.05                 # replacement-character share that marks a text layer as garbled
force_ocr_on_hidden = false          # false: the screen decides; true: OCR every flagged page

[screen]
sample_rate = 0.02                   # share of clean born-digital pages screened anyway
seed = 0
dpi = 200
suspicious_threshold = 0.15

[parse]
device = "auto"                      # Apple GPU on macOS, CUDA if present elsewhere; or "mps", "cuda", "cpu"
document_timeout_s = 1800.0
ocr_languages = []                   # OCR languages (Vision's tags); empty means automatic detection

[escalate]
mode = "cascade"                     # or "vlm-all": every OCR-derived page goes to the readers
agree_threshold = 0.8                # two competent readings of a real page score 0.8 to 0.95
ocr_confidence_threshold = 0.8
min_chars = 16                       # OCR text shorter than this on a page is escalated
preference = ["paddleocr-vl", "glm-ocr", "base"]
concurrency = 4                      # match the model server's batch slots

# A "layout" reader detects regions and reads each with its own prompt.
# A "page" reader receives the whole page as an image.
[readers.paddleocr-vl]
kind = "layout"
base_url = "http://127.0.0.1:8002/v1"  # the sidecar's page reader, in front of the model on :8000
model = "PaddlePaddle/PaddleOCR-VL-1.8"
license = "Apache-2.0"
dpi = 200                            # a PDF page is rendered at this resolution; an image is sent as it is
timeout_s = 300.0
# serve = ["sidecar/serve.sh", "paddleocr-vl"]  # escalate starts it for its pages, then stops it

[readers.glm-ocr]
base_url = "http://127.0.0.1:8001/v1"
model = "mlx-community/GLM-OCR-bf16"
prompt = "Text Recognition:"
license = "MIT"
response_format = "markdown"
max_tokens = 4096
timeout_s = 300.0
# serve = ["sidecar/serve.sh", "glm-ocr"]

[runner]
commit_every_units = 64
commit_every_seconds = 30.0
circuit_breaker = 5                  # consecutive transient failures that stop a stage

[sandbox]
enabled = {sandbox_enabled}                      # confine parsing stages (Seatbelt); c2m --no-sandbox
unit_timeout_s = 3600.0              # a unit still running after this is killed and recorded as hung

[policy]
allowed_model_licenses = ["Apache-2.0", "MIT"]

[assets]                             # deterministic figure, table, formula, and page extraction into CAS
enabled = true
dpi = 200
chart_dpi = 300
min_side = 64
min_pixels = 4096
max_side = 1536
page_max_side = 1536
pad_ratio = 0.015
max_aspect_ratio = 20.0
format = "png"                       # "png" or lossless "webp"
include_pages = true
include_tables = true
include_formulas = true
detect_vectors = true

[figures]                            # optional VLM enrichment for charts, photos, illustrations, diagrams
enabled = false
reader = "paddleocr-vl"              # the layout reader for a chart's data and an imaged table; "" for none
dpi = 200                            # a PDF page's figures are cut from a render at this resolution
min_share = 0.01                     # figures smaller than this share of their page are skipped
min_pixels = 4096                    # and crops or EPUB images with fewer pixels
max_side = 1536                      # a figure is scaled to fit this before a model sees it
page_ink = 0.5                       # a page with this share of its ink outside every element has a figure

[figures.describer]                  # a vision-language model says what each figure is and describes it
base_url = "http://127.0.0.1:8003/v1"  # sidecar/serve.sh describer: mlx-vlm on :8003
model = "mlx-community/Qwen4-35B-A3B-4bit"   # sees images when mlx-vlm serves it
license = "Apache-2.0"               # must be in policy.allowed_model_licenses
structured_output = true             # send the reply's JSON schema as response_format
extra = {{ enable_thinking = false, chat_template_kwargs = {{ enable_thinking = false }} }}
concurrency = 1                      # figures at once; match the server's batch slots
timeout_s = 300.0
max_tokens = 512                     # per reply: a kind and a few sentences
# revision = "…"                     # the served snapshot; recorded on every description
# serve = ["sidecar/serve.sh", "describer"]  # the figures stage starts it for its figures

# ---------------------------------------------------------------- curation

[compose]
chunk_chars = 1500                   # chunks pack blocks up to this size and never cross sections
max_chunk_chars = 4000               # longer blocks split at sentence ends, code and tables between lines

[language]
min_chars = 20                       # fewer letters than this: "und"
min_confidence = 0.5                 # a lower top probability: "und"

[pii]
phone_regions = ["US", "GB", "KR", "JP", "CN", "DE", "FR"]   # national formats; "+" numbers always
personal_contact_density = 0.5       # contact findings per 1,000 characters that make a document personal

[quality]                            # each chunk's heuristic signals; with a classifier, a learned 0-5 score
# classifier = "…"                   # trained by `c2m quality label`, then `c2m quality train NAME`

[quality.label]                      # `c2m quality label`: the generator scores a sample, once, to train on
chunks = 100_000                     # the most chunks asked about, sampled by content hash
min_chars = 200                      # shorter chunks, such as a lone heading, are not asked about
seed = 0
max_tokens = 256                     # per reply: a short reason, then the score

[sketch]
shingle_chars = 5                    # character windows, so CJK needs no word segmentation
permutations = 128
seed = 0

[cluster]
near_threshold = 0.8                 # estimated Jaccard similarity at which two documents are one work
split_seed = 0
splits = {{ train = 0.98, validation = 0.01, test = 0.01 }}   # whole works are held out, never chunks

[signing]
key = "~/.config/chaos-to-model/signing-key.pem"            # create it with `c2m keygen`

# ---------------------------------------------------------------- synthesis: `c2m synthesize`

[generator]                          # the local model that writes synthetic data: an OpenAI-compatible URL
base_url = "http://127.0.0.1:8080/v1"  # mlx_lm.server locally, or scripts/serve_model.py on Linux
model = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"   # outside the judge's model family
license = "Apache-2.0"               # must be in policy.allowed_model_licenses
structured_output = true             # send JSON schemas as response_format (mlx-lm ignores it)
extra = {{ chat_template_kwargs = {{ enable_thinking = false }} }}  # merged into every request: no thinking
concurrency = 4                      # match the server's batch slots
timeout_s = 600.0
# revision = "…"                     # the served snapshot; recorded on every synthetic row
# serve = ["mlx_lm.server", "--model", "mlx-community/gemma-4-26B-A4B-it-qat-4bit"]  # c2m starts and stops it
# serve = ["sidecar/serve.sh", "teacher"]  # required on Mac for vision recipes (mlx-vlm); vLLM on Linux

# [generators.bulk]                  # optional: the model writing qa, spa, focal and entigraph rows
# model = "…"                        # the same keys as [generator]; unset, [generator] writes them
# [generators.deep]                  # optional: dialogues, bridges, solve, multimodal; not the judge's family
# model = "…"

[synthesis]
context_chars = 3000                 # passages pack kept blocks up to this size, within top-level sections
min_context_chars = 400              # shorter passages are not used
context_images = 8                   # max extracted visual assets attached to a single context window

[recipes.qa]                         # grounded questions and answers: the sft, preference, and rl sets
kind = "qa"
source = "research"                  # the export profile whose view it reads
share = 1.0                          # share of that view's passages it uses, chosen by content hash
samples = 8                          # questions a passage, the kinds taking turns
seed = 0
temperature = 0.7
max_tokens = 768
kinds = ["fact", "explanation", "synthesis", "application", "counterfactual", "critique"]
rationale = false                    # also ask every kind but fact for a quoted rationale
generator = "bulk"                   # the generator role: [generators.bulk], else [generator]

[recipes.spa]                        # SPA's seven templates (key concepts, mind map, ...): corpus rows
kind = "spa"
source = "research"
share = 1.0
samples = 7                          # one a template
rounds = 1                           # times the templates are asked again, with new seeds
seed = 0
temperature = 0.8
max_tokens = 4096                    # a Korean passage costs about a token per character
templates = ["key-concepts", "mind-map", "implications", "critical-qa", "case-study", "discussion", "teacher"]
max_copy = 0.5                       # most of the output that may be copied verbatim
generator = "bulk"

[recipes.focal]                      # rewrites leading to a question's answer, then both: corpus rows
kind = "focal"
source = "research"
share = 1.0
samples = 6                          # rewrites a passage, one a distinct question
n_questions = 6                      # questions listed first
seed = 0
temperature = 0.7
max_tokens = 4096
max_copy = 0.5
generator = "bulk"

[recipes.dialogue]                   # one who knows less asks, one who knows more explains: corpus rows
kind = "dialogue"
source = "research"
share = 1.0
samples = 2
seed = 0
temperature = 0.8
max_tokens = 4096
roles = ["teacher-student", "layman-expert", "problem-solving", "interviewer-author"]
min_turns = 8
max_copy = 0.5
generator = "deep"

[recipes.bridge]                     # questions two passages answer together, through an entity both name
kind = "bridge"
source = "research"
share = 1.0
samples = 2                          # bridges a passage, each through another entity
seed = 0
temperature = 0.7
max_tokens = 2048
cross_work = true                    # a partner may come from another work in the same split
max_entities = 12
generator = "deep"

[recipes.solve]                      # worked problems where a passage states a procedure
kind = "solve"
source = "research"
share = 1.0
samples = 1
seed = 0
temperature = 0.7
max_tokens = 2048
generator = "deep"

[recipes.entigraph]                  # passages relating the passage's entities: synthetic corpus rows
kind = "entigraph"
source = "research"
share = 1.0
samples = 3
seed = 0
temperature = 0.8
max_tokens = 1024
max_entities = 12
max_copy = 0.5
generator = "bulk"

# [recipes.rephrase]                 # restatements in varied styles: off, since they add no knowledge
# kind = "rephrase"
# share = 0.02
# styles = ["encyclopedia", "textbook", "lecture", "faq", "dialogue", "plain"]

# Multimodal recipes (off by default; require extracted visual assets in CAS, add to a profile's recipes):
# [recipes.interleaved_qa]           # visual-first QA grounded in attached figure image(s)
# kind = "interleaved_qa"
# source = "research"
# share = 1.0
# samples = 2
# generator = "deep"
#
# [recipes.cross_modal_bridge]       # QA requiring both passage prose evidence and attached figure(s)
# kind = "cross_modal_bridge"
# source = "research"
# share = 1.0
# samples = 2
# generator = "deep"
#
# [recipes.visual_solve]             # step-by-step calculation from charts/diagrams (numeric verifier)
# kind = "visual_solve"
# source = "research"
# share = 1.0
# samples = 1
# generator = "deep"
#
# [recipes.figure_to_code]           # reconstruct figures as matplotlib/svg/mermaid code: corpus rows
# kind = "figure_to_code"
# source = "research"
# share = 1.0
# samples = 1
# generator = "deep"
#
# [recipes.visual_ground]            # normalized bounding-box localization in figures (bbox_iou verifier)
# kind = "visual_ground"
# source = "research"
# share = 1.0
# samples = 2
# generator = "deep"
#
# [recipes.contrastive_abstain]      # paired answerable + unanswerable visual QA teaching abstention
# kind = "contrastive_abstain"
# source = "research"
# share = 1.0
# samples = 1
# generator = "deep"

# ---------------------------------------------------------------- judging: `c2m judge`, `c2m calibrate`

[judge]                              # a local model that grades question-answer pairs against their evidence
base_url = "http://127.0.0.1:8080/v1"  # sidecar/serve.sh judge (Mac mlx-vlm, Linux vLLM), one at a time
model = "mlx-community/Qwen4-35B-A3B-4bit"   # best from another family than the generator's
license = "Apache-2.0"               # must be in policy.allowed_model_licenses
structured_output = true             # send the verdict's JSON schema as response_format
extra = {{ chat_template_kwargs = {{ enable_thinking = false }} }}  # merged into every request: no thinking
concurrency = 4                      # match the server's batch slots
timeout_s = 300.0
# revision = "…"                     # the served snapshot; recorded on every verdict
# serve = ["sidecar/serve.sh", "judge"]  # primary (mlx-vlm supports qwen4_moe; vLLM on Linux)
# serve = ["mlx_lm.server", "--model", "mlx-community/Qwen4-35B-A3B-4bit"]  # c2m starts and stops it
max_tokens = 512                     # per verdict, its reason included
min_labels = 200                     # your labels (`c2m calibrate`) a judge is measured on to be trusted
min_kappa = 0.6                      # its agreement with them (Cohen's kappa) before exports apply it
min_ac1 = 0.7                        # or Gwet's AC1, when under 15 % or over 85 % of labels say supported
per_language_labels = 50             # labels a language needs before exports apply the judge to it
min_specificity = 0.7                # share of the pairs you reject that it must reject too, in a language
min_negatives = 20                   # pairs you reject, in a language, before that share counts
max_position_bias = 0.1              # the most |P(first) - 0.5| over the evidence's two orders may be

# ---------------------------------------------------------------- span checking, in `c2m synthesize`

[spans]                              # LettuceDetect: fail a pair whose answer says what its evidence does not
enabled = false                      # needs the spans extra: uv sync --frozen --extra spans
base_url = "http://127.0.0.1:8005/v1"  # separate port from [generator] (:8080)
model = "KRLabsOrg/lettucedect-v2-qwen-2b"
license = "Apache-2.0"               # must be in policy.allowed_model_licenses
concurrency = 4
timeout_s = 120.0
max_tokens = 512                     # per reply: the unsupported spans it quotes
languages = ["en", "de", "fr", "es", "it", "pl", "zh-Hans"]  # what it was trained on; others go unchecked
# [spans.second_opinion]             # HHEM-2.1-Open, in-process: a flagged pair fails only if it agrees
# model = "vectara/hallucination_evaluation_model"
# revision = "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"   # its repository's code runs, so it is pinned
# license = "Apache-2.0"
# threshold = 0.5                    # at or above this score the evidence supports the answer
# languages = ["en"]

# ---------------------------------------------------------------- vetting: `c2m vet`

[vet]                                # checks of each pair that need no label, asked of the generator
checks = ["answerable_without", "necessary"]  # also: "visual_necessary", "prose_necessary", "difficulty_band"
max_tokens = 64                      # per reply: an answer, never an essay

# ---------------------------------------------------------------- the proxy loop: `c2m proxy EXPORT [OTHER]`

[proxy]                              # a small student tuned on an export's sft set, scored on held-out works
model = "mlx-community/Qwen3-4B-Instruct-2507-4bit"  # Hub student; best outside the generator's family
license = "Apache-2.0"               # must be in policy.allowed_model_licenses
# revision = "…"                     # the Hub snapshot; unset, the cached one, else the latest; recorded
iters = 300                          # LoRA steps, the same for every export: ~50 minutes on an M3 Max
batch_size = 4
learning_rate = 1e-5                 # mlx-lm's default, with its LoRA scale of 20
num_layers = 16                      # the last layers that get adapters; -1 for all
max_seq_length = 4096                # tokens per training row; a 3,000-character Korean passage fits
seed = 0
max_tokens = 64                      # per reply to a held-out question

# ---------------------------------------------------------------- metadata: `c2m metadata describe`

[describe]                           # a local model reads each document and finds its metadata
base_url = "http://127.0.0.1:8080/v1"
model = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
license = "Apache-2.0"               # must be in policy.allowed_model_licenses
# revision = "…"                     # the served snapshot; recorded on every description
extra = {{ chat_template_kwargs = {{ enable_thinking = false }} }}  # merged into every request: no thinking
concurrency = 1                      # documents at once; raise only if the server has batch slots
timeout_s = 300.0
require = ["title", "creators", "issued"]   # a document missing any of these is described by default
max_turns = 12                       # model replies per document
max_tokens = 1536                    # per reply
page_chars = 2000                    # characters of a page the model reads at once (Korean: ~1 token each)
context_tokens = 32768               # capped by the server's max_model_len, if it reports one
guidelines = ""                      # your house style, added to the instructions verbatim

[describe.web]
search = "searxng"                   # "searxng" (start it with sidecar/search.sh) or "off"
searxng_url = "http://127.0.0.1:8888"
max_searches = 6                     # per document
max_fetches = 8                      # per document
sensitivity = ["public"]             # documents whose metadata may be looked up online

# ---------------------------------------------------------------- decontamination: at every `c2m export`

[decontamination]                    # training rows are screened against held-out pairs, and these too
benchmarks = []                      # public evaluation files: JSON Lines (its strings) or text (one a line)

[decontamination.embedding]          # a semantic pass over the sft set's training rows; off by default
enabled = false                      # `c2m serve-embeddings` serves via MLX (Mac, Linux --extra cuda/cpu)
base_url = "http://127.0.0.1:8004/v1"  # an OpenAI-compatible /embeddings URL
model = "mlx-community/Qwen3-Embedding-4B-4bit-DWQ"
license = "Apache-2.0"               # must be in policy.allowed_model_licenses
revision = "b5d88f1fe49b50d2ac01b4692ca2d387f14f9c72"  # the snapshot served, and recorded with the screen
threshold = 0.85                     # cosine similarity at or above which a row counts as a reworded copy
batch = 32                           # texts per request
timeout_s = 300.0

# ---------------------------------------------------------------- exports: `c2m export NAME`

[exports.public]                     # what may be published
rights = ["public-domain", "open-license"]
sensitivity = ["public"]             # "public", "personal", "private"
honor_optouts = true                 # TDM reservations, C2PA "notAllowed", robots "noai"
languages = []                       # empty: every language
unit = "document"                    # "document" (whole documents) or "section" (top-level sections)
drop_sections = ["front", "toc", "index"]
drop_labels = ["document_index"]     # "figure" leaves out model-written descriptions; "chart", chart data
boilerplate_works = 3                # a block in this many works is boilerplate; 0 keeps every block
boilerplate_min_chars = 40
redact = ["email", "phone", "ip_address", "payment_card", "iban", "kr_rrn", "us_ssn", "passport_mrz"]
unresolved_pages = "exclude"         # pages still awaiting OCR review: "exclude" or "include"
min_chars = 200                      # shorter rows are dropped (section units merge first)
tokenizer = "o200k_base"             # token_count's tiktoken encoding: "o200k_base" or "cl100k_base"
tokens = false                       # also write each shard as token ids, tokens/*.bin: for from-scratch runs
sign = true
shard_rows = 50_000
shard_bytes = 536_870_912            # a shard also closes at 512 MiB of text
# Optional quality filters, per chunk: min_letter_ratio, max_replacement_ratio, max_repetition
recipes = []                         # synthesis recipes whose output this export includes
max_synthetic_share = 0.5            # the most of each split's characters synthetic rows may hold
sets = ["sft", "preference", "rl"]   # the fine-tuning sets qa pairs become
abstain_share = 0.2                  # qa pairs that also get "the passage does not say" variants
sft_abstain = false                  # also teach those in sft; off: preference pairs alone (over-refusal)
rationale = "none"                   # "inline": a pair's quoted rationale opens its sft answer
trainer = "trl"                      # "trl", "mlx", "mlx-vlm", "verl", or "openai"
judge = true                         # once your labels trust a judge (`c2m calibrate`), it filters the pairs

[exports.research]                   # a private research corpus; unset keys take the built-in defaults
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["qa", "spa", "focal", "dialogue", "bridge", "solve", "entigraph"]

# [exports.research.questions]       # a second question writer for held-out works: `c2m questions`
# writer = "judge"                   # [judge]'s model, or a table like [generator]; not a generator's family
# splits = ["validation", "test"]    # the works it asks of; its questions go to questions/, never trained on
# samples = 8

[exports.quick]                      # `c2m make`'s default: a folder to a dataset with nothing done by hand
rights = ["public-domain", "open-license", "licensed", "unknown"]   # unchecked rights: never publish it
sensitivity = ["public", "personal"]
recipes = ["qa", "spa", "focal", "dialogue", "bridge", "solve", "entigraph"]
judge = false                        # no judge filters its pairs: trusting one takes 200 of your labels

# [exports.control]                  # a control work no model has seen: its second writer's questions alone
# control_work = "<work id>"         # no recipe synthesizes from it; other profiles still admit its text
# rights = ["public-domain", "open-license", "licensed", "unknown"]
# [exports.control.questions]
"""


_LINUX_DEFAULT_LINES: dict[str, tuple[tuple[str, str], ...]] = {
    "[readers.glm-ocr]": (('model = "mlx-community/GLM-OCR-bf16"', 'model = "zai-org/GLM-OCR"'),),
    "[figures.describer]": (
        ('model = "mlx-community/Qwen4-35B-A3B-4bit"', 'model = "Qwen/Qwen4-35B-A3B-FP8"'),
    ),
    "[generator]": (
        ('model = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"', 'model = "Qwen/Qwen4-35B-A3B-FP8"'),
    ),
    "[judge]": (('model = "mlx-community/Qwen4-35B-A3B-4bit"', 'model = "google/gemma-4-26B-A4B-it"'),),
    "[proxy]": (
        (
            'model = "mlx-community/Qwen3-4B-Instruct-2507-4bit"',
            'model = "mlx-community/gemma-4-e2b-it-4bit"',
        ),
    ),
    "[describe]": (
        ('model = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"', 'model = "Qwen/Qwen4-35B-A3B-FP8"'),
    ),
}
_LINUX_DROP_PREFIXES = ('# serve = ["mlx_lm.server",',)
_LINUX_SANDBOX_LINE = (
    "enabled = false                      # Seatbelt is macOS-only; parse documents unconfined on Linux\n"
)


def platform_config_toml(template: str, platform: str | None = None) -> str:
    target = sys.platform if platform is None else platform
    if target != "linux":
        return template
    section = ""
    lines: list[str] = []
    for line in template.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped.split("#", 1)[0].strip()
        if stripped.startswith(_LINUX_DROP_PREFIXES):
            continue
        if section == "[sandbox]" and stripped.startswith(("enabled = true", "enabled = false")):
            lines.append(_LINUX_SANDBOX_LINE)
            continue
        updated = line
        for old, new in _LINUX_DEFAULT_LINES.get(section, ()):
            if old in updated:
                updated = updated.replace(old, new, 1)
        lines.append(updated)
    return "".join(lines)
