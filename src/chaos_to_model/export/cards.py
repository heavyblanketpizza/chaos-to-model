from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import PurePosixPath
from typing import Literal

from pydantic import Field

from chaos_to_model.config import ExportProfile
from chaos_to_model.core.curation import SensitivityLevel
from chaos_to_model.core.judging import Agreement
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.rights import AcquisitionMethod, AcquisitionPath, RightsStatus, UseProfile
from chaos_to_model.core.synthesis import SetKind, Trainer
from chaos_to_model.export.decontamination import Decontamination
from chaos_to_model.export.records import METADATA_ISSUED, RowRights
from chaos_to_model.export.sets import split_file
from chaos_to_model.store.rows import ClassifierMetrics, ExportFile

MANIFEST_FORMAT = "chaos-to-model/export/5"
DISCLOSURE_FORMAT = "chaos-to-model/disclosure/6"
_ID_BYTES = 4


class Conventions(Frozen):
    export_version: int
    offsets: Literal["codepoint"]
    char_span: str
    bbox_unit: Literal["pt"]
    coord_origin: Literal["TOPLEFT"]
    rotation: str
    tokenizer: str
    tokenizer_sha256: str
    quality_signal_set: str
    aipref_vocabulary: str
    metadata_issued: str


class DocumentEntry(Frozen):
    doc_sha256: str
    work_id: str
    split: str
    media_type: str
    language: str
    rows: int
    chars: int
    rights: RowRights
    sensitivity: SensitivityLevel
    synthetic_chars: int = 0


class SetSummary(Frozen):
    name: SetKind
    files: tuple[ExportFile, ...]
    splits: dict[str, int]


class SpansSummary(Frozen):
    checkers: dict[str, str]
    second_opinions: dict[str, str] = Field(default_factory=dict[str, str])
    checked: dict[str, int]
    unchecked: dict[str, int] = Field(default_factory=dict[str, int])


class SetsSummary(Frozen):
    renderer: str
    renderer_sha256: str
    trainer: Trainer
    verifier: str | None
    abstention: dict[str, int]
    variation: dict[str, int] = Field(default_factory=dict)
    variants: tuple[ExportFile, ...] = ()
    sets: tuple[SetSummary, ...]
    vetting: dict[str, int] = Field(default_factory=dict)
    questions: dict[str, int] = Field(default_factory=dict)
    spans: SpansSummary | None = None
    decontamination: Decontamination | None = None
    decontaminated: ExportFile | None = None
    alt: tuple[ExportFile, ...] = ()
    alt_questions: dict[str, int] = Field(default_factory=dict)
    assets: tuple[ExportFile, ...] = ()

    @property
    def files(self) -> tuple[ExportFile, ...]:
        report = () if self.decontaminated is None else (self.decontaminated,)
        sets = (file for summary in self.sets for file in summary.files)
        return (*sets, *self.variants, *report, *self.alt, *self.assets)


class RecipeSummary(Frozen):
    name: str
    kind: str
    generators: tuple[str, ...]
    prompt_ids: tuple[str, ...]
    rows: int
    checks: tuple[str, ...]


class MetadataSummary(Frozen):
    described_rows: int = 0
    described_documents: int = 0
    models: tuple[str, ...] = ()
    web_lookup: bool = False
    dropped: int = 0


class JudgeSummary(Frozen):
    judges: tuple[Agreement, ...]
    trusted: tuple[str, ...]
    min_labels: int
    min_kappa: float
    licenses: dict[str, str]
    min_ac1: float | None = None
    per_language_labels: int | None = None
    min_specificity: float | None = None
    min_negatives: int | None = None
    languages: tuple[Agreement, ...] = ()
    trusted_languages: dict[str, tuple[str, ...]] = Field(default_factory=dict[str, tuple[str, ...]])
    ungated: dict[str, int] = Field(default_factory=dict[str, int])
    max_position_bias: float | None = None


class TokensSummary(Frozen):
    dtype: Literal["<u4"]
    end_of_text: int
    files: tuple[ExportFile, ...]

    @property
    def splits(self) -> dict[str, int]:
        ids = Counter[str]()
        for file in self.files:
            ids[file.path.removeprefix("tokens/").split("-")[0]] += file.bytes // _ID_BYTES
        return dict(sorted(ids.items()))


class QualityClassifierSummary(Frozen):
    name: str
    version: str
    weights_sha256: str
    rubric_id: str
    labeller: str
    labels: int
    metrics: ClassifierMetrics | None
    scored_rows: int


class Summary(Frozen):
    profile: str
    policy: ExportProfile
    toolkit: str
    shards: tuple[ExportFile, ...]
    documents: tuple[DocumentEntry, ...]
    languages: dict[str, int]
    excluded: dict[str, int]
    dropped_blocks: dict[str, int]
    redactions: dict[str, int]
    first_ingested: str | None
    last_ingested: str | None
    synthetic_rows: int
    conventions: Conventions
    synthetic_chars: int = 0
    synthesis: tuple[RecipeSummary, ...] = ()
    sets: SetsSummary | None = None
    synthetic_excluded: dict[str, int] = Field(default_factory=dict[str, int])
    generator_licenses: dict[str, str] = Field(default_factory=dict[str, str])
    metadata: MetadataSummary = Field(default_factory=MetadataSummary)
    judge: JudgeSummary | None = None
    tokens: TokensSummary | None = None
    quality_classifier: QualityClassifierSummary | None = None
    image_count: int = 0

    @property
    def splits(self) -> dict[str, int]:
        rows = Counter[str]()
        for shard in self.shards:
            rows[shard.path.removeprefix("data/").split("-")[0]] += shard.rows or 0
        return dict(sorted(rows.items()))

    @property
    def rows(self) -> int:
        return sum(self.splits.values())

    @property
    def chars(self) -> int:
        return sum(document.chars for document in self.documents)

    @property
    def works(self) -> int:
        return len({document.work_id for document in self.documents})

    @property
    def unchecked_rights(self) -> int:
        return sum(1 for document in self.documents if document.rights.status is RightsStatus.UNKNOWN)


class Manifest(Frozen):
    format: Literal["chaos-to-model/export/5"] = MANIFEST_FORMAT
    summary: Summary
    files: tuple[ExportFile, ...]
    signed_by: str | None


def _tally(documents: Iterable[DocumentEntry], key: Callable[[DocumentEntry], str | None]) -> dict[str, int]:
    counts = Counter(key(document) or "none" for document in documents)
    return dict(sorted(counts.items()))


def _method(document: DocumentEntry) -> str | None:
    method = document.rights.acquisition.method
    return None if method is None else method.value


def license_of(rights: RowRights) -> str:
    if rights.license:
        return rights.license if " " in rights.license else f"https://spdx.org/licenses/{rights.license}.html"
    if rights.status is RightsStatus.PUBLIC_DOMAIN:
        return "https://creativecommons.org/publicdomain/mark/1.0/"
    return f"LicenseRef-c2m-{rights.status.value}"


_CROISSANT_CONTEXT = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "arrayShape": "cr:arrayShape",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "containedIn": "cr:containedIn",
    "cr": "http://mlcommons.org/croissant/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "description": {"@container": "@language"},
    "equivalentProperty": "cr:equivalentProperty",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileObject": "cr:fileObject",
    "fileProperty": "cr:fileProperty",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isArray": "cr:isArray",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "name": {"@container": "@language"},
    "parentField": "cr:parentField",
    "path": "cr:path",
    "prov": "http://www.w3.org/ns/prov#",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "samplingRate": "cr:samplingRate",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
}

_FIELDS = (
    (
        "id",
        "sc:Text",
        "SHA-256 of the row's document and text (and, for a synthetic row, generator and prompt).",
    ),
    ("text", "sc:Text", "The text: a whole document, or one of its top-level sections."),
    ("doc_sha256", "sc:Text", "SHA-256 of the original file the text came from."),
    ("work_id", "sc:Text", "The work the document belongs to; editions and duplicates share it."),
    ("split", "sc:Text", "The split; whole works are held out, never parts of them."),
    ("work_size", "sc:Integer", "Documents in the work: editions, exact and near duplicates."),
    ("near_duplicate_count", "sc:Integer", "Other documents with the same or nearly the same text."),
    ("captured_at", "sc:DateTime", "When the document's file was captured: its modification time at ingest."),
    (
        "created_at",
        "sc:Text",
        (
            "When the document was made, best effort (EDTF level 0): its issued date, else its file's own "
            "creation date; null on synthetic rows."
        ),
    ),
    ("source", "sc:Text", "SHA-256 of the folder the document came from, first 16 hex digits."),
    (
        "quality_score",
        "sc:Float",
        "A learned estimate, 0 to 5, of how much the row teaches; null without a quality classifier.",
    ),
    ("chars", "sc:Integer", "Unicode code points in the text."),
    ("token_count", "sc:Integer", "Tokens in the text, counted by the tokenizer the next field names."),
    ("tokenizer", "sc:Text", "The tiktoken encoding that counted token_count."),
    ("language", "sc:Text", "BCP-47 language holding most of the row's characters, or und."),
    ("language_script", "sc:Text", "ISO 15924 script of that language's letters."),
    ("language_score", "sc:Float", "Mean language-identification confidence of the text in that language."),
    ("language_share", "sc:Float", "Share of the row's characters in that language."),
)
_NESTED = (
    "identifiers (ISBN, OCLC, LCCN), section_spans and page_ends (code-point offsets into text), quality "
    "(named signals under a versioned set, per section too), rights (legal basis, jurisdiction, acquisition "
    "and where the copy came from, opt-out evidence with IETF AIPREF values, the uses the rights cover), "
    "synthesis (null unless generated; names the generator and its license), flags, lineage (every "
    "source page, box, and frame), blocks (interleaved text and image sequence), and images (embedded "
    "figure binaries in HuggingFace Image struct layout)"
)
_SHARDS = "parquet-shards"


def croissant(summary: Summary) -> dict[str, object]:
    name = f"c2m-{summary.profile}"
    licenses = sorted({license_of(document.rights) for document in summary.documents})
    return {
        "@context": _CROISSANT_CONTEXT,
        "@type": "sc:Dataset",
        "conformsTo": ["http://mlcommons.org/croissant/1.1", _RAI],
        "name": name,
        "description": _description(summary),
        "license": licenses,
        "version": _calendar_version(summary.last_ingested),
        "datePublished": summary.last_ingested or "1970-01-01",
        "citeAs": f"{name}: {summary.rows} rows from {len(summary.documents)} documents, exported by "
        f"{summary.toolkit} under the {summary.profile!r} profile.",
        "inLanguage": sorted(language for language in summary.languages if language != "und"),
        "isLiveDataset": False,
        "keywords": ["chaos-to-model", "continued pretraining", "provenance"],
        "prov:wasGeneratedBy": {
            "@type": "prov:Activity",
            "name": f"c2m export {summary.profile}",
            "prov:wasAssociatedWith": {"@type": "prov:SoftwareAgent", "name": summary.toolkit},
        },
        "prov:wasDerivedFrom": [
            {"@id": f"urn:sha256:{document.doc_sha256}"} for document in summary.documents
        ],
        "odrl:hasPolicy": _usage_policy(summary, name),
        **_rai(summary),
        "distribution": [*_corpus_files(summary), *_token_files(summary), *_set_files(summary)],
        "recordSet": [*_corpus_records(summary), *_set_records(summary)],
    }


_RAI = "http://mlcommons.org/croissant/RAI/1.0"
_COMPETING = "a product competing with a source's own market"


def _usage_policy(summary: Summary, name: str) -> dict[str, object]:
    uses = {document.rights.use_profile for document in summary.documents}
    permission: dict[str, object] = {
        "@type": "odrl:Permission",
        "odrl:target": {"@id": f"urn:c2m:{name}"},
        "odrl:action": {"@id": "odrl:use"},
    }
    if UseProfile.RESEARCH in uses:
        permission["odrl:constraint"] = _purpose("odrl:eq", "research")
    elif UseProfile.NON_COMPETING in uses:
        permission["odrl:constraint"] = _purpose("odrl:neq", _COMPETING)
    return {
        "@type": "odrl:Set",
        "odrl:uid": {"@id": f"urn:c2m:{name}:policy"},
        "odrl:permission": [permission],
    }


def _purpose(operator: str, purpose: str) -> dict[str, object]:
    return {
        "@type": "odrl:Constraint",
        "odrl:leftOperand": {"@id": "odrl:purpose"},
        "odrl:operator": {"@id": operator},
        "odrl:rightOperand": purpose,
    }


def _rai(summary: Summary) -> dict[str, object]:
    policy = summary.policy
    collected = (
        {}
        if summary.first_ingested is None
        else {"rai:dataCollectionTimeframe": [summary.first_ingested, summary.last_ingested]}
    )
    return {
        "rai:dataCollection": (
            "Files ingested from local folders by chaos-to-model, hashed and triaged, parsed natively or by "
            "OCR, and curated; each row's lineage names its source pages."
        ),
        **collected,
        "rai:dataPreprocessingProtocol": [
            "one edition per work: exact and near duplicates collapsed",
            f"blocks repeated across {policy.boilerplate_works} or more works dropped as boilerplate",
            f"sections dropped: {', '.join(policy.drop_sections) or 'none'}",
            f"personal data redacted to typed placeholders: {', '.join(policy.redact) or 'none'}",
        ],
        "rai:personalSensitiveInformation": (
            f"{sum(summary.redactions.values())} redactions; documents admitted at sensitivity "
            f"{', '.join(level.value for level in policy.sensitivity)}."
        ),
    }


def _corpus_files(summary: Summary) -> list[dict[str, object]]:
    if not summary.shards:
        return []
    return [
        *(_file_object(shard) for shard in summary.shards),
        _file_set(_SHARDS, "application/x-parquet", "data/*.parquet"),
    ]


def _images_field() -> dict[str, object]:
    return {
        "@type": "cr:Field",
        "@id": "corpus/images",
        "name": "images",
        "description": "Extracted figures, charts, tables, and visual assets interleaved with the text.",
        "dataType": "sc:ImageObject",
        "isArray": True,
        "repeated": True,
        "source": {
            "fileSet": {"@id": _SHARDS},
            "extract": {"column": "images"},
            "transform": [{"jsonPath": "bytes"}],
        },
    }


def _corpus_records(summary: Summary) -> list[dict[str, object]]:
    if not summary.shards:
        return []
    fields = [_field("corpus", column, meaning, data_type, _SHARDS) for column, data_type, meaning in _FIELDS]
    extra = [_metadata_field(), *([_images_field()] if summary.image_count > 0 else [])]
    described = f"One row per document or top-level section. Nested columns: {_NESTED}."
    return [_record_set("corpus", described, [*fields, *extra])]


def _record_set(name: str, description: str, fields: list[dict[str, object]]) -> dict[str, object]:
    return {"@type": "cr:RecordSet", "@id": name, "name": name, "description": description, "field": fields}


_SOURCE = "Where the value came from: human, model, embedded (the file's own metadata), heading, or null."
_CREATOR_FIELDS = (
    ("name", "The creator's name as the document writes it."),
    ("kind", "person or organization; null for a name read from the file's own metadata."),
    ("role", "author, editor, translator, illustrator, or contributor."),
)


def _metadata_field() -> dict[str, object]:
    def leaf(meaning: str, *path: str) -> dict[str, object]:
        return {
            "@type": "cr:Field",
            "@id": "/".join(("corpus", "metadata", *path)),
            "name": path[-1],
            "description": meaning,
            "dataType": "sc:Text",
            "source": {
                "fileSet": {"@id": _SHARDS},
                "extract": {"column": "metadata"},
                "transform": [{"jsonPath": key} for key in path],
            },
        }

    def group(name: str, meaning: str, parts: Iterable[tuple[str, str]]) -> dict[str, object]:
        return {
            "@type": "cr:Field",
            "@id": f"corpus/metadata/{name}",
            "name": name,
            "description": meaning,
            "subField": [leaf(about, name, part) for part, about in parts],
        }

    sources = ((name, _SOURCE) for name in ("title", "creators", "publisher", "issued"))
    return {
        "@type": "cr:Field",
        "@id": "corpus/metadata",
        "name": "metadata",
        "description": "The document's metadata at export time; null on a synthetic row. The row's language "
        "is in its own fields.",
        "subField": [
            leaf("The document's title.", "title"),
            {**group("creators", "The document's creators, in order.", _CREATOR_FIELDS), "isArray": True},
            leaf("The document's publisher.", "publisher"),
            leaf(f"When the document was issued: {METADATA_ISSUED}.", "issued"),
            group(
                "sources",
                "Where each field came from; a null value from a human was decided absent.",
                sources,
            ),
            leaf("model@revision of the description behind any field whose source is model.", "described_by"),
        ],
    }


_ENCODINGS = {
    ".parquet": "application/x-parquet",
    ".bin": "application/octet-stream",
    ".jsonl": "application/jsonlines",
    ".json": "application/json",
    ".py": "text/x-python",
    ".png": "image/png",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

_SET_ROWS = {
    SetKind.SFT: "a passage and a question, and the answer to learn",
    SetKind.PREFERENCE: "a passage and a question, a chosen reply and a rejected one",
    SetKind.RL: "a passage and a question to answer in the passage's own words, scored by rl/verifier.py",
}
_SET_ID = ("id", "SHA-256 of the row's set and content; meta.parquet holds its provenance.")
_SET_FIELDS: dict[SetKind, tuple[tuple[str, str], ...]] = {
    SetKind.SFT: (_SET_ID,),
    SetKind.PREFERENCE: (_SET_ID,),
    SetKind.RL: (
        _SET_ID,
        ("answer", "The short answer, words of the passage, that the verifier scores replies against."),
    ),
}


def _field(record: str, column: str, meaning: str, data_type: str, file_set: str) -> dict[str, object]:
    return {
        "@type": "cr:Field",
        "@id": f"{record}/{column}",
        "name": column,
        "description": meaning,
        "dataType": data_type,
        "source": {"fileSet": {"@id": file_set}, "extract": {"column": column}},
    }


def _file_set(name: str, encoding: str, includes: str) -> dict[str, object]:
    return {
        "@type": "cr:FileSet",
        "@id": name,
        "name": name,
        "encodingFormat": encoding,
        "includes": includes,
    }


def _file_object(file: ExportFile, description: str | None = None) -> dict[str, object]:
    described = {} if description is None else {"description": description}
    return {
        "@type": "cr:FileObject",
        "@id": file.path,
        "name": file.path,
        **described,
        "contentUrl": file.path,
        "encodingFormat": _ENCODINGS[file.path[file.path.rindex(".") :]],
        "sha256": file.sha256,
    }


def _token_files(summary: Summary) -> list[dict[str, object]]:
    if summary.tokens is None:
        return []
    tokenizer, end = summary.conventions.tokenizer, summary.tokens.end_of_text
    return [
        _file_object(
            file,
            f"The token ids of data/{PurePosixPath(file.path).stem}.parquet's rows in {tokenizer}, in row "
            f"order, each followed by end-of-text (id {end}), as little-endian uint32.",
        )
        for file in summary.tokens.files
    ]


def _set_files(summary: Summary) -> list[dict[str, object]]:
    if summary.sets is None:
        return []
    return [
        *(_file_object(file) for file in summary.sets.files),
        *(
            _file_set(f"{each.name.value}-jsonl", "application/jsonlines", f"{each.name.value}/*.jsonl")
            for each in summary.sets.sets
        ),
    ]


_TRAINER_NAMES = {
    "trl": "TRL's conversational message lists",
    "mlx": "mlx-lm-lora's strings",
    "mlx-vlm": "mlx-vlm multimodal conversations",
    "verl": "VeRL GRPO prompt and reward_model records",
    "openai": "OpenAI chat and DPO message records",
}


def _set_records(summary: Summary) -> list[dict[str, object]]:
    if summary.sets is None:
        return []
    trainer = _TRAINER_NAMES[summary.sets.trainer]
    return [
        _record_set(
            each.name.value,
            f"One row per {_SET_ROWS[each.name]}, rendered for {trainer}.",
            [
                _field(each.name.value, column, meaning, "sc:Text", f"{each.name.value}-jsonl")
                for column, meaning in _SET_FIELDS[each.name]
            ],
        )
        for each in summary.sets.sets
    ]


def _description(summary: Summary) -> str:
    return (
        f"{summary.rows} rows ({summary.chars} characters) from {len(summary.documents)} documents in "
        f"{summary.works} works, exported by {summary.toolkit} under the {summary.profile!r} profile. "
        "Every row carries its lineage (source document, pages, and boxes), its rights at export time, "
        "and flags; a row read from a document also carries the document's metadata, with each field's "
        "source."
    )


def _calendar_version(date: str | None) -> str:
    if date is None:
        return "0.0.0"
    year, month, day = (int(part) for part in date.split("-"))
    return f"{year}.{month}.{day}"


_SIZES = ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"), (1_000_000, "100K<n<1M"))
_HF_LICENSES = frozenset(
    {"cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0", "cc-by-nc-4.0", "mit", "apache-2.0", "odc-by"}
)


def dataset_card(summary: Summary) -> str:
    licenses = {license_of(document.rights) for document in summary.documents}
    spdx = {document.rights.license for document in summary.documents}
    single = next(iter(spdx)) if len(spdx) == 1 else None
    license_id = single.lower() if single and single.lower() in _HF_LICENSES else "other"
    languages = sorted({tag.split("-")[0] for tag in summary.languages if tag != "und"})
    size = next((label for limit, label in _SIZES if summary.rows < limit), "n>1M")
    lines = ["---", f"license: {license_id}"]
    if license_id == "other":
        lines += [f"license_name: {'multiple' if len(licenses) > 1 else 'see-disclosure'}"]
        lines += ["license_link: disclosure.json"]
    lines += ["language:", *(f"- {language}" for language in languages)] if languages else []
    has_images = summary.image_count > 0 or bool(summary.sets and summary.sets.assets)
    tasks = ["- text-generation", *(["- image-text-to-text"] if has_images else [])]
    lines += [
        f"pretty_name: c2m {summary.profile}",
        "size_categories:",
        f"- {size}",
        "task_categories:",
        *tasks,
        "tags:",
        "- chaos-to-model",
        "configs:",
        *_configs(summary),
        "---",
        "",
        *_datasheet(summary),
    ]
    return "\n".join(lines) + "\n"


def _configs(summary: Summary) -> list[str]:
    configs: list[tuple[str, list[tuple[str, str]]]] = []
    if summary.splits:
        configs.append(("default", [(split, f"data/{split}-*.parquet") for split in summary.splits]))
    for each in () if summary.sets is None else summary.sets.sets:
        name = each.name.value
        configs.append((name, [(split, f"{name}/{split_file(split)}.jsonl") for split in each.splits]))
    return [
        line
        for name, splits in configs
        for line in (
            f"- config_name: {name}",
            "  data_files:",
            *(line for split, path in splits for line in (f"  - split: {split}", f"    path: {path}")),
        )
    ]


def _datasheet(summary: Summary) -> list[str]:
    documents = summary.documents
    return [
        f"# c2m {summary.profile}",
        "",
        _description(summary),
        "",
        *_unpublishable(summary),
        "## Contents",
        "",
        "| Split | Rows |",
        "|-------|-----:|",
        *(f"| {split} | {rows} |" for split, rows in summary.splits.items()),
        "",
        "| Language | Characters |",
        "|----------|-----------:|",
        *(f"| {language} | {chars} |" for language, chars in sorted(summary.languages.items())),
        "",
        "## Sources",
        "",
        _table("Rights status", _tally(documents, lambda d: d.rights.status.value)),
        _table("Jurisdiction of the rights status", _tally(documents, lambda d: d.rights.jurisdiction)),
        _table("License", _tally(documents, lambda d: d.rights.license)),
        _table("Acquisition", _tally(documents, _method)),
        _table("Media type", _tally(documents, lambda d: d.media_type)),
        f"Ingested between {summary.first_ingested or 'unknown'} and {summary.last_ingested or 'unknown'}.",
        "",
        "## Curation",
        "",
        _table("Documents excluded, by reason", summary.excluded),
        _table("Blocks dropped, by reason", summary.dropped_blocks),
        _table("Personal data redacted, by kind", summary.redactions),
        (
            f"Admitted rights: {', '.join(status.value for status in summary.policy.rights)}. "
            f"Admitted sensitivity: {', '.join(level.value for level in summary.policy.sensitivity)}. "
            f"Text-and-data-mining reservations honored: {'yes' if summary.policy.honor_optouts else 'no'}. "
            + _synthetic(summary.synthetic_rows)
        ),
        "",
        *_row_format(summary),
        *_metadata(summary),
        *_synthesis(summary),
        "## Provenance and verification",
        "",
        (
            "Every row's `lineage` names the original file (by SHA-256), the pages and boxes the text came "
            "from, and every step that produced it. `manifest.json` lists every file with its SHA-256; when "
            "`model.sig` is present, check the whole export with:"
        ),
        "",
        "```bash",
        "model_signing verify key --signature model.sig --public_key signing-key.pub .",
        "```",
        "",
        f"Made with {summary.toolkit}.",
    ]


def _unpublishable(summary: Summary) -> list[str]:
    if not summary.unchecked_rights:
        return []
    return [
        (
            f"**Not for publishing.** No one has checked the rights of {summary.unchecked_rights} of its "
            f"{len(summary.documents)} documents (status `unknown`), so it may hold text you may not share. "
            "Keep it private; to publish, assert what may be done with each document (`c2m rights`) and "
            "export a profile that admits only what may be shared, such as `public`."
        ),
        "",
    ]


def _synthesis(summary: Summary) -> list[str]:
    if not summary.synthesis and summary.sets is None:
        return []
    generators = sorted(
        f"{generator} ({summary.generator_licenses.get(generator, 'license unrecorded')})"
        for generator in {generator for recipe in summary.synthesis for generator in recipe.generators}
    )
    lines = [
        "## Synthetic data",
        "",
        (
            f"Generated by {', '.join(generators) or 'no generator'} from passages of the documents above, "
            "each passage cut from exactly the text this export holds, redactions included. Every row passed "
            "deterministic checks: quotes exist in their passage, no number or personal data was invented, "
            "nothing was truncated or copied wholesale, and the language is the passage's. "
            + _judged(summary)
        ),
        "",
        "| Recipe | Kind | Rows | Checks every row passed |",
        "|---|---|---:|---|",
        *(
            f"| {recipe.name} | {recipe.kind} | {recipe.rows} | {', '.join(recipe.checks)} |"
            for recipe in summary.synthesis
        ),
        "",
        _table("Synthetic rows left out, by reason", summary.synthetic_excluded),
    ]
    sets = summary.sets
    if sets is None:
        return lines
    return [*lines, *(line for note in _set_notes(summary, sets) for line in (note, ""))]


def _set_notes(summary: Summary, sets: SetsSummary) -> list[str]:
    trainer_notes: list[str] = []
    if sets.trainer == "mlx":
        trainer_notes.append("mlx-lm reads the validation split as `valid.jsonl` and needs it non-empty.")
    if sets.trainer == "mlx-vlm" or sets.assets:
        trainer_notes.append("Multimodal sets stage images under `assets/` alongside JSONL/Parquet rows.")
    extra_trainer = f" {' '.join(trainer_notes)}" if trainer_notes else ""
    notes = [
        (
            f"The fine-tuning sets ({', '.join(each.name.value for each in sets.sets)}) are rendered by "
            f"`{sets.renderer}` (templates SHA-256 `{sets.renderer_sha256}`). {_TRAINING[sets.trainer]}"
            f"{extra_trainer} Each set's `meta.parquet` holds every row's provenance, keyed by `id`."
        )
    ]
    if sets.verifier is not None:
        has_images = summary.image_count > 0 or bool(sets.assets) or sets.trainer == "mlx-vlm"
        verifiers_note = (
            " Supported task-matched verifiers include `exact`, `numeric`, `bbox_iou`, and `anls`."
            if has_images
            else ""
        )
        notes.append(
            f"RL rows are scored by `rl/verifier.py` ({sets.verifier}): pass its `reward` to TRL's "
            f"GRPOTrainer, or register its `score` as a custom reward elsewhere.{verifiers_note}"
        )
    if sets.variants:
        made = ", ".join(
            f"{name} {count}" for name, count in sets.variation.items() if not name.startswith("no_")
        )
        notes.append(
            f"`variants/rl.jsonl` holds each RL task in other forms for the proxy loop ({made}): "
            "closed-book by the work's title; of a distractor passage, where the right reply "
            "abstains; and of twins with one number changed or one sentence added. They are for "
            "evaluation only: do not train on them. Each names the RL row it varies (`of`)."
        )
    if sets.alt:
        notes.append(_alt(summary, sets))
    if sets.spans is not None:
        notes.append(_spanned(sets.spans))
    notes.append(_vetted(sets.vetting))
    if repeated := sets.questions.get("repeated", 0):
        notes.append(
            f"{repeated} pairs repeated a question an earlier passage of their work asked, ignoring "
            "case and punctuation, and were left out with every row they would have made."
        )
    if sets.decontamination is not None:
        notes.append(_decontaminated(sets.decontamination))
    return notes


_ALT_LEFT_OUT = ("no_short_answer", "repeated", "same_as_own")


def _alt(summary: Summary, sets: SetsSummary) -> str:
    made = ", ".join(
        f"{split} {count}" for split, count in sets.alt_questions.items() if split not in _ALT_LEFT_OUT
    )
    policy = summary.policy
    if policy.control_work is not None:
        works = (
            f"control work `{policy.control_work}`, a document no model had seen: no recipe synthesized "
            "from it, and this export holds its questions alone, none of its text as corpus rows"
        )
    else:
        splits = ", ".join(policy.questions.splits) if policy.questions is not None else "held-out"
        works = f"the works of the {splits} splits"
    return (
        f"`questions/rl.jsonl` holds RL tasks a second question writer, of another family than the "
        f"generators, asked of {works} ({made}), with the qa recipe's prompts and checks. Its `meta.parquet` "
        "says `source = \"alt\"`, as their variants' does; every other row's says `own`. They are for "
        "evaluation only: do not train on them."
    )


def _decontaminated(report: Decontamination) -> str:
    screened = sum(found.screened for found in report.sets.values())
    removed = sum(found.removed for found in report.sets.values())
    by_set = ", ".join(f"{name} {found.removed}" for name, found in report.sets.items())
    long = sum(found.long for found in report.sets.values())
    return (
        f"Every training row ({screened}) was screened (`{report.method}`) against what the proxy asks of "
        f"held-out works: the passages and gold answers of {report.targets} held-out pairs. A row "
        f"sharing a run of {report.flag} words with any of them left the train split: {removed} did "
        f"({by_set}), {long} of them sharing a run of {report.long}. `decontamination.json` names each, and "
        f"the held-out pairs it shares a run with. {_benchmarks(report)} {_semantic(report)}{_visual(report)}"
    )


def _visual(report: Decontamination) -> str:
    found = report.visual
    if found is None:
        return ""
    return (
        f" A visual screen (`{found.method}`, pHash threshold {found.phash_threshold}, embedding "
        f"threshold {found.embedding_threshold}) checked {found.screened} image-bearing training rows "
        f"against {found.targets} held-out targets and removed {found.removed}."
    )


def _benchmarks(report: Decontamination) -> str:
    if not report.benchmarks:
        return "No public benchmark was a target."
    named = ", ".join(
        f"`{found.name}` ({found.items} item{'' if found.items == 1 else 's'})" for found in report.benchmarks
    )
    return f"Public benchmark items were targets too, as held-out passages are: {named}."


def _semantic(report: Decontamination) -> str:
    found = report.embedding
    if found is None:
        return "No semantic (embedding) screen ran."
    return (
        f"The sft set's {found.screened} training rows were then compared by meaning (`{found.method}`, "
        f"`{found.model}`): {found.removed} whose question and answer came within cosine {found.threshold} "
        f"of a held-out pair's, or of a benchmark item, left the train split."
    )


def _spanned(spans: SpansSummary) -> str:
    checkers = "; ".join(f"{label} ({license_})" for label, license_ in spans.checkers.items())
    checked = ", ".join(f"{count} in {language}" for language, count in spans.checked.items())
    text = (
        f"Before any judge, a span checker, {checkers}, read each pair's answer against its evidence, and a "
        f"pair with a span its evidence does not support was rejected: {sum(spans.checked.values())} pairs "
        f"here passed it ({checked})."
    )
    if spans.second_opinions:
        opinions = "; ".join(f"{label} ({license_})" for label, license_ in spans.second_opinions.items())
        text += f" A flag rejected a pair only when {opinions} also found its answer unsupported."
    if spans.unchecked:
        unread = ", ".join(f"{count} in {language}" for language, count in spans.unchecked.items())
        text += (
            f" {sum(spans.unchecked.values())} pairs were not read by one ({unread}): their language is not "
            "one it was trained on, or the checker was off when they were made."
        )
    return text


def _vetted(vetting: dict[str, int]) -> str:
    vetted = vetting.get("vetted", 0)
    if not vetted:
        return (
            "No pair was vetted (`c2m vet`), so whether a model answers a question without its passage, or "
            "without its evidence, was not checked."
        )
    trivial, unnecessary = vetting.get("trivial", 0), vetting.get("unnecessary", 0)
    withheld = (
        vetting.get("rl_trivial", 0)
        + vetting.get("rl_unnecessary", 0)
        + vetting.get("rl_visual_unnecessary", 0)
        + vetting.get("rl_prose_unnecessary", 0)
        + vetting.get("rl_difficulty_band", 0)
    )
    preference = (
        vetting.get("preference_unnecessary", 0)
        + vetting.get("preference_visual_unnecessary", 0)
        + vetting.get("preference_prose_unnecessary", 0)
    )
    extra: list[str] = []
    if visual := vetting.get("visual_unnecessary", 0):
        extra.append(f"{visual} it answered with a blank image (`visual_unnecessary`)")
    if prose := vetting.get("prose_unnecessary", 0):
        extra.append(f"{prose} it answered from the figure alone (`prose_unnecessary`)")
    if band := vetting.get("difficulty_band", 0):
        extra.append(f"{band} fell outside the rollout difficulty band (`difficulty_band`)")
    extra_note = f" Additionally, {', '.join(extra)}." if extra else ""
    return (
        f"{vetted} pairs were vetted by asking the generator their question again: {trivial} it answered "
        f"from the work's title alone (`trivial`), and {unnecessary} it still answered with the sentences "
        f"of their evidence taken out (`necessary` false).{extra_note} Their sft rows stay. They gave no RL "
        f"task in the training split ({withheld} withheld) and no preference pair ({preference} withheld); "
        "held-out RL tasks stay, as proxy questions. `meta.parquet` marks each row `trivial` and `necessary`."
    )


def _judged(summary: Summary) -> str:
    if not summary.policy.judge:
        return (
            f"The {summary.profile!r} profile applies no judge: no model's verdict filtered its "
            "question-answer pairs, whatever a judge in the workspace found, so whether an answer follows "
            "from its evidence was not checked."
        )
    judge = summary.judge
    if judge is None or not judge.judges:
        return "No model judged the rows, so whether an answer follows from its evidence was not checked."
    generators = {generator for recipe in summary.synthesis for generator in recipe.generators}
    trusted = [found for found in judge.judges if found.judge_id in judge.trusted]
    if trusted:
        measured = "; ".join(_measured(found, judge, generators) for found in trusted)
        where = "; ".join(_where(found, judge) for found in trusted)
        applied = (
            f"Each question-answer pair was then graded against its own evidence by a judge, {measured}, "
            f"and the sets hold only pairs it found supported in the languages it is trusted in ({where}). "
            "Synthetic corpus rows were not judged."
        )
        return " ".join((applied, *_languages(judge)))
    measured = "; ".join(_measured(found, judge, generators) for found in judge.judges)
    unapplied = (
        f"A judge graded the question-answer pairs against their evidence, {measured}, but is not trusted "
        f"in any language: {_gate(judge)}. Its verdicts were not applied, so whether an answer follows "
        "from its evidence was not checked."
    )
    return " ".join((unapplied, *_languages(judge)))


def _where(found: Agreement, judge: JudgeSummary) -> str:
    languages = judge.trusted_languages.get(found.judge_id, ())
    return f"{found.judge} in {', '.join(languages) or 'every language'}"


def _gate(judge: JudgeSummary) -> str:
    labels = f"{judge.min_labels} labels"
    if judge.per_language_labels is not None:
        labels += f", {judge.per_language_labels} of them in a language"
    skew = (
        ""
        if judge.min_ac1 is None
        else f", or a Gwet's AC1 of {judge.min_ac1} when fewer than 15 % or more than 85 % say supported"
    )
    floor = (
        ""
        if judge.min_specificity is None or judge.min_negatives is None
        else (
            f", once it rejects {judge.min_specificity:.0%} of the pairs people reject in a language, "
            f"{judge.min_negatives} of them at least"
        )
    )
    if judge.max_position_bias is None:
        return f"it needs {labels}, and a Cohen's kappa of at least {judge.min_kappa} on them{skew}{floor}"
    return (
        f"it needs {labels}, for support and for correctness each, a Cohen's kappa of at least "
        f"{judge.min_kappa} on both{skew}{floor}, and a P(first) within {judge.max_position_bias} of 0.5"
    )


def _languages(judge: JudgeSummary) -> tuple[str, ...]:
    sentences = [
        f"Per language, {found.judge} reached {', '.join(_statistics(each) for each in measured)}."
        for found in judge.judges
        if (measured := [each for each in judge.languages if each.judge_id == found.judge_id and each.labels])
    ]
    if judge.ungated:
        kept = ", ".join(f"{count} in {language}" for language, count in judge.ungated.items())
        sentences.append(
            f"Pairs in a language no judge is trusted in were kept unjudged ({kept}): their answers were not "
            "checked against their evidence."
        )
    return tuple(sentences)


def _statistics(found: Agreement) -> str:
    kappa = "undefined" if found.kappa is None else f"{found.kappa:.2f}"
    ac1 = "undefined" if found.ac1 is None else f"{found.ac1:.2f}"
    share = "" if found.prevalence is None else f", {found.prevalence:.0%} labelled supported"
    rejects = (
        ""
        if found.specificity is None
        else f", rejecting {found.specificity:.0%} of the {found.negatives} pairs people rejected"
    )
    return f"in {found.language} kappa {kappa} and AC1 {ac1} on {found.labels} labels{share}{rejects}"


def _measured(found: Agreement, judge: JudgeSummary, generators: set[str]) -> str:
    kappa = "undefined" if found.kappa is None else f"{found.kappa:.2f}"
    own = ", the generator's own model" if found.judge in generators else ""
    license_ = judge.licenses.get(found.judge, "license unrecorded")
    measured = (
        f"{found.judge} ({license_}{own}), at Cohen's kappa {kappa} against {found.labels} human labels"
    )
    if judge.max_position_bias is None:
        return measured
    correctness, p_first = found.correctness, found.p_first
    correct = "undefined" if correctness.kappa is None else f"{correctness.kappa:.2f}"
    order = "" if p_first is None else f", with a P(first) of {p_first:.2f} over the evidence's two orders"
    return f"{measured} of support and {correct} against {correctness.labels} of correctness{order}"


_TRAINING = {
    "trl": (
        "Rows are rendered for TRL: SFT rows are prompt-completion, which TRL trains on the answer alone. "
        'For mlx-lm or mlx-lm-lora, export with `trainer = "mlx"`.'
    ),
    "mlx": (
        "Rows are rendered for mlx-lm and mlx-lm-lora: SFT rows are `messages`, so pass `--mask-prompt` to "
        "train on the answer alone."
    ),
    "mlx-vlm": (
        "Rows are rendered for mlx-vlm: multimodal rows carry `messages` with image placeholders and a "
        "top-level `images` list."
    ),
    "verl": (
        "Rows are rendered for VeRL: RL rows include `prompt`, `data_source`, and `reward_model` with "
        "ground truth answers."
    ),
    "openai": (
        "Rows are rendered in canonical OpenAI chat and preference formats (`messages` and "
        "`input`/`preferred_output`/`non_preferred_output`)."
    ),
}


def _synthetic(rows: int) -> str:
    return "No row is synthetic." if rows == 0 else f"{rows} rows are synthetic; each names its generator."


def _quality_score(classifier: QualityClassifierSummary | None) -> str:
    if classifier is None:
        return "`quality_score` is null: no quality classifier was configured."
    found = classifier.metrics
    agreement = (
        "It had no held-out documents to be measured on."
        if found is None
        else (
            f"On {found.labels} labels of documents it was not trained on, it is off by {found.mae} "
            f"points on average, with a Spearman correlation of {found.spearman}, and calls a chunk "
            f"{found.threshold} or better with an F1 of {found.f1}."
        )
    )
    return (
        f"`quality_score` is the quality classifier `{classifier.name}`'s estimate, 0 to 5, of how much a "
        "row teaches, its chunks' scores weighted by characters; `quality.classifiers` names it with its "
        f"version `{classifier.version}`. It learned {classifier.labels} labels by `{classifier.labeller}` "
        f"under rubric `{classifier.rubric_id[:16]}`. {agreement} {classifier.scored_rows} rows carry a "
        "score. It is a ranking input, never a filter: no row was dropped for it."
    )


def _row_format(summary: Summary) -> list[str]:
    conventions = summary.conventions
    unit = "one top-level section" if summary.policy.unit == "section" else "one whole document"
    return [
        "## Row format",
        "",
        (
            f"Rows are in chaos-to-model export format {conventions.export_version}. "
            f"Each row is {unit}. Every offset in a row — `section_spans`, `page_ends` — counts Unicode code "
            "points, as Python indexes strings: JavaScript (UTF-16) and Rust (bytes) readers must convert. "
            "`section_spans` partition `text`, one span per section's own text, with its title, depth, kind, "
            "language, and quality, so a reader can drop a section or cut the row into sections; `page_ends` "
            "mark where each page's text ends, so `text[previous end:end]` is a page."
        ),
        "",
        (
            "`captured_at` is when a document's file was captured (its modification time when first "
            "ingested), `created_at` when the document was made as far as its metadata or file says, never "
            "guessed from `captured_at`, and `source` the folder it came from, hashed: rows sharing a "
            "`source` came from one place. Of a work's editions the export keeps the native format first, "
            "then a PDF, then page images, and within a format the latest captured, then the longest."
        ),
        "",
        (
            "`rights.acquisition.path` says where a copy came from (from its rights holder, scanned from a "
            "copy lawfully held, a public source, a crawl, the owner's own work, or a source not entitled to "
            "give it), and `rights.use_profile` which uses its rights cover; either is null when no one "
            "asserted it. A copy recorded as destroyed is never exported. A synthetic row's "
            "`synthesis.generator_license` names its generator's license, and `synthesis.derivative_clause` "
            "whether that license reaches what is made with the output."
        ),
        "",
        _quality_score(summary.quality_classifier),
        "",
        (
            f"`token_count` is counted by tiktoken's `{conventions.tokenizer}` (BPE file SHA-256 "
            f"`{conventions.tokenizer_sha256}`). Quality signals are the "
            f"`{conventions.quality_signal_set}` set. "
            "Opt-out evidence states preferences in the IETF AIPREF vocabulary "
            f"`{conventions.aipref_vocabulary}`, mapped from the signals beside it."
        ),
        "",
        (
            f"Boxes in `lineage` are in PDF points, origin {conventions.coord_origin}, in the page's "
            f"{conventions.rotation} frame: the page as a viewer shows it, already turned clockwise by its "
            "`/Rotate`. Each source's `frame` gives that page's size, the DPI of the raster the reader read, "
            "and `page_rotation`, the `/Rotate` in degrees: a turn already made, not one to apply, needed "
            "only to turn a box back into the PDF's unrotated coordinates. A source's `char_span` indexes "
            f"{conventions.char_span}."
        ),
        "",
        *_tokens(summary),
    ]


def _tokens(summary: Summary) -> list[str]:
    if summary.tokens is None:
        return []
    return [
        (
            "Beside each `data/<shard>.parquet`, `tokens/<shard>.bin` holds its rows' token ids in "
            f"`{summary.conventions.tokenizer}`, in row order, each row followed by end-of-text (id "
            f"{summary.tokens.end_of_text}), as little-endian uint32: read one with "
            '`numpy.memmap(path, dtype="<u4")`. A row\'s ids begin at the sum of `token_count + 1` over the '
            "rows before it in its shard, so every token leads back to its row and its lineage."
        ),
        "",
    ]


def _metadata(summary: Summary) -> list[str]:
    made = summary.metadata
    described = (
        f"Rows with a field a model described: {made.described_rows}, by {', '.join(made.models)}, which "
        f"{'searched the web' if made.web_lookup else 'read only the documents'}."
        if made.described_rows
        else "No row has a field a model described."
    )
    return [
        "## Metadata",
        "",
        (
            "Every row read from a document has `metadata`: its title, creators, publisher, and date issued "
            f"({summary.conventions.metadata_issued}); a synthetic row's is null. `sources` says where each "
            "came from: `human` (a person decided it, and a null value was decided absent), `model` (a model "
            "found it in the document or on the web; `described_by` names the model), `embedded` (the file's "
            "own metadata, whose author is often the account that made the file), or `heading` (the "
            "document's first heading, for a title). The row's "
            f"language is in its own fields. {described} Metadata values left out because they held personal "
            f"data: {made.dropped}."
        ),
        "",
    ]


def _table(title: str, counts: Mapping[str, int]) -> str:
    if not counts:
        return f"{title}: none.\n"
    rows = "\n".join(f"| {key} | {value} |" for key, value in sorted(counts.items()))
    return f"| {title} | Count |\n|---|---:|\n{rows}\n"


def disclosure(summary: Summary) -> dict[str, object]:
    documents = summary.documents
    excluded_by_sensitivity = sum(
        count for reason, count in summary.excluded.items() if reason.startswith("sensitivity:")
    )
    return {
        "format": DISCLOSURE_FORMAT,
        "profile": summary.profile,
        "toolkit": summary.toolkit,
        "sources": {
            "documents": len(documents),
            "works": summary.works,
            "media_types": _tally(documents, lambda d: d.media_type),
            "rights_statuses": _tally(documents, lambda d: d.rights.status.value),
            "jurisdictions": _tally(documents, lambda d: d.rights.jurisdiction),
            "licenses": _tally(documents, lambda d: d.rights.license),
            "acquisition": _tally(documents, _method),
        },
        "content": {
            "rows": summary.rows,
            "characters": summary.chars,
            "splits": summary.splits,
            "languages": dict(sorted(summary.languages.items())),
        },
        "collection": {"first_ingested": summary.first_ingested, "last_ingested": summary.last_ingested},
        "processing": {
            "excluded_documents": summary.excluded,
            "dropped_blocks": summary.dropped_blocks,
            "duplicate_documents_collapsed": summary.excluded.get("duplicate", 0),
            "metadata": {
                "described_documents": summary.metadata.described_documents,
                "models": list(summary.metadata.models),
                "web_lookup": summary.metadata.web_lookup,
            },
        },
        "personal_information": {
            "redactions": summary.redactions,
            "sensitivity_admitted": [level.value for level in summary.policy.sensitivity],
            "documents_excluded_by_sensitivity": excluded_by_sensitivity,
            "redacted_kinds": [kind.value for kind in summary.policy.redact],
            "metadata_values_dropped": summary.metadata.dropped,
        },
        "rights_reservations": {
            "honored": summary.policy.honor_optouts,
            "documents_excluded": summary.excluded.get("opted_out", 0),
            "mechanisms": [
                "TDMRep",
                "C2PA training-and-mining assertion (cawg.training-mining, and the legacy c2pa one)",
                "robots noai",
                f"IETF AIPREF ({summary.conventions.aipref_vocabulary}), mapped from the above",
            ],
        },
        "synthetic_data": {
            "rows": summary.synthetic_rows,
            "share": round(summary.synthetic_rows / summary.rows, 6) if summary.rows else 0.0,
            "characters": summary.synthetic_chars,
            "generators": sorted(
                {generator for recipe in summary.synthesis for generator in recipe.generators}
            ),
            "recipes": {
                recipe.name: {"kind": recipe.kind, "rows": recipe.rows} for recipe in summary.synthesis
            },
            "fine_tuning_sets": {}
            if summary.sets is None
            else {
                each.name.value: sum(each.splits.values())
                for each in sorted(summary.sets.sets, key=lambda each: each.name.value)
            },
            "verification": _verification(summary),
            "span_checker": None
            if summary.sets is None or summary.sets.spans is None
            else summary.sets.spans.model_dump(mode="json"),
            "judge": None if summary.judge is None else _judge_facts(summary.judge),
            "excluded": dict(sorted(summary.synthetic_excluded.items())),
            "generator_licenses": dict(sorted(summary.generator_licenses.items())),
        },
        "eu_ai_act_article_53_1_d": _article_53(summary),
        "frameworks": {
            "eu_ai_act_public_summary": "eu_ai_act_article_53_1_d",
            "california_ab_2013": {
                "sources or owners": "sources",
                "number and types of data points": "content",
                "intellectual property status": "sources.rights_statuses",
                "purchased or licensed": "sources.acquisition",
                "personal information": "personal_information",
                "cleaning and processing": "processing",
                "collection dates": "collection",
                "synthetic data": "synthetic_data",
            },
        },
    }


_TEMPLATE_SOURCES = {
    "2.1": "2.1 Publicly available datasets",
    "2.2.1": "2.2.1 Datasets commercially licensed by rightsholders or their representatives",
    "2.2.2": "2.2.2 Private datasets obtained from other third parties",
    "2.3": "2.3 Data crawled and scraped from online sources",
    "2.4": "2.4 User data",
    "2.6": "2.6 Other sources of data",
}
_FROM_THIRD_PARTIES = frozenset({AcquisitionPath.RIGHTSHOLDER, AcquisitionPath.LAWFUL_SCAN})


def _template_source(document: DocumentEntry) -> str:
    rights = document.rights
    match rights.acquisition.path:
        case AcquisitionPath.PUBLIC_SOURCE:
            return "2.1"
        case AcquisitionPath.WEB_CRAWL:
            return "2.3"
        case AcquisitionPath.USER_CREATED:
            return "2.4"
        case path if path in _FROM_THIRD_PARTIES:
            licensed = rights.status is RightsStatus.LICENSED or (
                rights.acquisition.method is AcquisitionMethod.LICENSE
            )
            return "2.2.1" if licensed else "2.2.2"
        case _:
            return "2.6"


def _article_53(summary: Summary) -> dict[str, object]:
    placed: dict[str, list[DocumentEntry]] = {key: [] for key in _TEMPLATE_SOURCES}
    for document in summary.documents:
        placed[_template_source(document)].append(document)

    def listed(key: str) -> dict[str, object]:
        found = placed[key]
        facts: dict[str, object] = {
            "documents": len(found),
            "characters": sum(document.chars - document.synthetic_chars for document in found),
            "rights_statuses": _tally(found, lambda d: d.rights.status.value),
        }
        if key == "2.6":
            facts["acquisition_paths"] = _tally(found, lambda d: d.rights.acquisition.path)
        return facts

    sources: dict[str, object] = {heading: listed(key) for key, heading in _TEMPLATE_SOURCES.items()}
    sources["2.5 Synthetic data"] = {
        "rows": summary.synthetic_rows,
        "characters": summary.synthetic_chars,
        "generators": dict(sorted(summary.generator_licenses.items())),
    }
    set_images = len(summary.sets.assets) if summary.sets is not None else 0
    has_images = summary.image_count > 0 or set_images > 0
    image_total = summary.image_count or set_images
    return {
        "note": (
            "Input for a general-purpose AI model provider's public summary under Article 53(1)(d) of the EU "
            "AI Act, under the headings of the Commission's template. Documents are placed by where their "
            "copy came from (rights.acquisition.path); one whose path was not asserted is under 2.6."
        ),
        "1. General information": {
            "1.1 Provider identification": None,
            "1.2 Model identification": None,
            "1.3 Modalities, overall training data size and other characteristics": {
                "modalities": ["text", "image"] if has_images else ["text"],
                "rows": summary.rows,
                "characters": summary.chars,
                **({"images": image_total} if has_images else {}),
                "languages": dict(sorted(summary.languages.items())),
                "collection": {
                    "first_ingested": summary.first_ingested,
                    "last_ingested": summary.last_ingested,
                },
            },
        },
        "2. List of data sources": dict(sorted(sources.items())),
        "3. Data processing aspects": {
            "3.1 Respect of reservation of rights from text and data mining exception or limitation": (
                "rights_reservations"
            ),
            "3.2 Removal of illegal content": (
                "The toolkit runs no classifier of illegal content. It redacts personal data and excludes "
                "documents by sensitivity (personal_information)."
            ),
            "3.3 Other information": {
                "destroyed_copies_excluded": summary.excluded.get("destroyed", 0),
                "duplicate_documents_collapsed": summary.excluded.get("duplicate", 0),
            },
        },
    }


def _verification(summary: Summary) -> str:
    judge = summary.judge
    if not summary.policy.judge:
        return "deterministic checks only; the profile applies no judge"
    if judge is None or not judge.judges:
        return "deterministic checks only; no model judged the rows"
    if judge.trusted:
        return (
            "deterministic checks; question-answer pairs also by a judge model trusted against human labels"
        )
    return (
        "deterministic checks; a judge model graded the question-answer pairs but was not trusted or applied"
    )


def _judge_facts(judge: JudgeSummary) -> dict[str, object]:
    return {
        "applied": bool(judge.trusted),
        "min_labels": judge.min_labels,
        "min_kappa": judge.min_kappa,
        "min_ac1": judge.min_ac1,
        "per_language_labels": judge.per_language_labels,
        "min_specificity": judge.min_specificity,
        "min_negatives": judge.min_negatives,
        "max_position_bias": judge.max_position_bias,
        "judges": [
            {
                "model": found.judge,
                "license": judge.licenses.get(found.judge),
                "verdicts": found.verdicts,
                **_agreement_facts(found),
                "trusted": found.judge_id in judge.trusted,
                "trusted_languages": list(judge.trusted_languages.get(found.judge_id, ())),
                "languages": {
                    each.language: _agreement_facts(each)
                    for each in judge.languages
                    if each.judge_id == found.judge_id and each.language is not None
                },
            }
            for found in judge.judges
        ],
        "unjudged_by_language": dict(judge.ungated),
    }


def _agreement_facts(found: Agreement) -> dict[str, object]:
    return {
        "labels": found.labels,
        "kappa": found.kappa,
        "ac1": found.ac1,
        "pabak": found.pabak,
        "prevalence": found.prevalence,
        "specificity": found.specificity,
        "negatives": found.negatives,
        "correctness_labels": found.correctness.labels,
        "correctness_kappa": found.correctness.kappa,
        "correctness_ac1": found.correctness.ac1,
        "p_first": found.p_first,
    }
