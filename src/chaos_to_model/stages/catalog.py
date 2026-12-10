import re
from collections.abc import Iterable, Mapping, Sequence
from typing import ClassVar, Literal

from chaos_to_model.adapters.credentials import read_credentials
from chaos_to_model.adapters.metadata import read_metadata
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import CatalogConfig
from chaos_to_model.core.curation import AIPREF_VOCABULARY, SectionKind
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.metadata import is_placeholder_title
from chaos_to_model.identifiers import find_isbns, find_lccns, find_oclc_numbers, typed_identifier
from chaos_to_model.pipeline.stage import StageContext
from chaos_to_model.stages.annotate import Composition, CompositionStage
from chaos_to_model.stages.common import step
from chaos_to_model.store.rows import (
    AiPref,
    CatalogRow,
    Identifier,
    ObjectRow,
    Preference,
    RightsSignal,
    TableName,
)

HEAD_BLOCKS, TAIL_BLOCKS = 40, 20
HEAD_PAGES = 6

_CC_URL = re.compile(r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)/(\d\.\d)", re.IGNORECASE)
_CC_NAME = re.compile(r"\bCC[ -](BY(?:[ -](?:NC|SA|ND))*)[ -](\d\.\d)\b")
_CC0 = re.compile(r"\bCC0\b")
_KOGL = re.compile(
    r"공공누리(?:\W{0,3}(?:제\s*)?([1-4])\s*유형)?|\bKOGL\b(?:\W{0,3}type\s*([1-4]))?", re.IGNORECASE
)
_COPYRIGHT = re.compile(r"(?:[©ⓒ][^\d\n]{0,40}?|(?:\(c\)|\bcopyright\b)\s*(?:[©ⓒ]\s*)?)\d{4}", re.IGNORECASE)
_GUTENBERG = re.compile(r"project gutenberg", re.IGNORECASE)
_PUBLIC_DOMAIN = re.compile(r"\bpublic domain\b", re.IGNORECASE)
_NOAI = re.compile(r"\bnoai\b")
_MAX_SIGNAL = 200
_RESERVING_USES = frozenset({"notAllowed", "constrained"})
_TRAINING = frozenset({"ai_training", "ai_generative_training"})


def text_signals(blocks: Sequence[str]) -> tuple[tuple[Identifier, ...], tuple[RightsSignal, ...]]:
    joined = "\n".join(blocks)
    identifiers = {
        (scheme, value)
        for scheme, finder in (("isbn", find_isbns), ("oclc", find_oclc_numbers), ("lccn", find_lccns))
        for value in finder(joined)
    }
    signals = dict.fromkeys(
        (kind, value[:_MAX_SIGNAL]) for text in blocks for kind, value in _signals_in(text)
    )
    return _typed(identifiers), tuple(
        RightsSignal.model_validate({"kind": kind, "value": value, "source": "text"})
        for kind, value in signals
    )


def _signals_in(text: str) -> Iterable[tuple[str, str]]:
    if notice := _COPYRIGHT.search(text):
        yield "copyright", text[notice.start() :].partition("\n")[0]
    for match in _CC_URL.finditer(text):
        family, name, version = (part.lower() for part in match.groups())
        if family == "licenses":
            yield "license", f"CC-{name.upper()}-{version}"
        elif name == "zero":
            yield "license", f"CC0-{version}"
        elif name == "mark":
            yield "public_domain", f"Public Domain Mark {version}"
    for match in _CC_NAME.finditer(text):
        yield "license", f"CC-{match[1].replace(' ', '-')}-{match[2]}"
    if _CC0.search(text):
        yield "license", "CC0-1.0"
    for match in _KOGL.finditer(text):
        kind = match[1] or match[2]
        yield "license", f"KOGL Type {kind}" if kind else "KOGL"
    if _GUTENBERG.search(text) and _PUBLIC_DOMAIN.search(text):
        yield "public_domain", "Project Gutenberg"


def opted_out(signals: Iterable[RightsSignal]) -> bool:
    return any(
        (signal.kind == "tdm_reservation" and signal.value.strip() == "1")
        or (signal.kind in _TRAINING and signal.value in _RESERVING_USES)
        or (signal.kind == "robots" and _NOAI.search(signal.value.lower()) is not None)
        for signal in signals
    )


def aipref_of(signals: Iterable[RightsSignal]) -> AiPref:
    signals = tuple(signals)
    allowed = any(signal.kind in _TRAINING and signal.value == "allowed" for signal in signals)
    inference = {signal.value for signal in signals if signal.kind == "ai_inference"}
    ai_use: Preference | None = (
        "n" if inference & _RESERVING_USES else "y" if "allowed" in inference else None
    )
    train_ai: Preference | None = "n" if opted_out(signals) else "y" if allowed else None
    return AiPref(vocabulary=AIPREF_VOCABULARY, train_ai=train_ai, ai_use=ai_use, search=None)


def _typed(identifiers: Iterable[tuple[str, str]]) -> tuple[Identifier, ...]:
    return tuple(
        Identifier.model_validate({"scheme": scheme, "value": value})
        for scheme, value in sorted(set(identifiers))
    )


def _title_of(
    embedded: str | None, heading: str | None
) -> tuple[str | None, Literal["embedded", "heading"] | None]:
    if embedded and not (heading and is_placeholder_title(embedded)):
        return embedded, "embedded"
    return (heading, "heading") if heading else (None, None)


def copyright_window(composition: Composition) -> list[str]:
    references = {s.section_no for s in composition.sections if s.kind is SectionKind.REFERENCES}
    blocks = [block for block in composition.blocks if block.section_no not in references]
    return [blocks[index].text for index in window([block.pages for block in blocks])]


def window(pages: Sequence[Sequence[int]]) -> list[int]:
    count = len(pages)
    early = (index for index, on in enumerate(pages) if on and on[0] <= HEAD_PAGES)
    return sorted({*range(min(HEAD_BLOCKS, count)), *range(max(count - TAIL_BLOCKS, 0), count), *early})


class CatalogStage(CompositionStage[CatalogConfig]):
    name: ClassVar[str] = "catalog"
    version: ClassVar[int] = 6
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("c2pa-python", "pypdfium2", "pypdf", "pillow")

    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]:
        media = MediaType(composition.media_type)
        original = ctx.objects.path_of(composition.doc_sha256)
        embedded = read_metadata(original, media)
        credentials, credential_errors = read_credentials(original, media)
        from_text_ids, from_text = text_signals(copyright_window(composition))
        signals = (
            *(
                RightsSignal.model_validate({"kind": s.kind, "value": s.value, "source": s.source})
                for s in (*embedded.signals, *credentials)
            ),
            *from_text,
        )
        identifiers = _typed(
            [
                *((identifier.scheme, identifier.value) for identifier in from_text_ids),
                *(typed for identifier in embedded.identifiers if (typed := typed_identifier(identifier))),
            ]
        )
        title, title_source = _title_of(embedded.title, composition.summary.title)
        row = composition.make_row(
            CatalogRow,
            producer,
            lineage=composition.summary.lineage.extend(step(ctx, self, tool="c2pa-python")),
            title=title,
            authors=embedded.authors,
            publisher=embedded.publisher,
            issued=embedded.issued,
            language=embedded.language,
            isbns=tuple(identifier.value for identifier in identifiers if identifier.scheme == "isbn"),
            signals=signals,
            opted_out=opted_out(signals),
            errors=(*embedded.errors, *credential_errors),
            identifiers=identifiers,
            aipref=aipref_of(signals),
            title_source=title_source,
            creator_tool=embedded.creator_tool,
            pdf_producer=embedded.producer,
            created=embedded.created,
            modified=embedded.modified,
            subject=embedded.subject,
            keywords=embedded.keywords or None,
        )
        return {"catalog": [row]}
