import threading
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from datetime import date
from pathlib import PurePath
from typing import ClassVar, cast

import duckdb

from chaos_to_model.adapters.agent import ChatClient, run_agent
from chaos_to_model.adapters.web import Web
from chaos_to_model.config import ChatModelIdentity, DescribeConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.errors import InvalidOutputError
from chaos_to_model.core.metadata import MetadataField
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.annotate import Composition
from chaos_to_model.stages.common import document_lineage, step
from chaos_to_model.stages.describe.dossier import DocumentView, page_texts, render
from chaos_to_model.stages.describe.prompt import prompt_id, system
from chaos_to_model.stages.describe.session import DescribeSession
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import CatalogRow, DescriptionRow, make_object
from chaos_to_model.store.tables import quote

KNOWN_IN_FILE = {
    MetadataField.TITLE: (
        "k.title is not null and coalesce(k.title_source, 'embedded') = 'embedded' "
        "and not is_placeholder_title(k.title)"
    ),
    MetadataField.CREATORS: "len(list_filter(k.authors, lambda a: not is_placeholder_name(a))) > 0",
    MetadataField.PUBLISHER: "k.publisher is not null and not is_placeholder_name(k.publisher)",
    MetadataField.ISSUED: "embedded_issued(k.issued) is not null",
}
_DECIDED = ", ".join(
    f"bool_or({field} is not null or list_contains(cleared, '{field}')) as {field}" for field in MetadataField
)
_SETTLED = ", ".join(
    f"coalesce(d.{field}, false) or coalesce({known}, false) as {field}"
    for field, known in KNOWN_IN_FILE.items()
)
_CANDIDATES = f"""
    with decided as (select doc_sha256, {_DECIDED} from t_metadata_decisions group by doc_sha256)
    select k.doc_sha256, {_SETTLED}
    from current_catalog k
    join current_compositions c on c.doc_sha256 = k.doc_sha256
    join current_documents doc on doc.doc_sha256 = k.doc_sha256 and doc.triage.verdict = 'accepted'
    left join decided d on d.doc_sha256 = k.doc_sha256
    order by k.doc_sha256
"""  # noqa: S608
_CANDIDATE_COLUMNS = tuple(KNOWN_IN_FILE)
_TEXTS = """
    select c.doc_sha256, c.text_sha256 from current_compositions c
    join current_catalog k using (doc_sha256) where list_contains(?, c.doc_sha256)
"""
_PATHS = "select path from t_files where doc_sha256 = ? and edition_sha256 is null"
_LEVEL = "select level from document_sensitivity where doc_sha256 = ?"
_COMPOSITION = "select producer from current_compositions where doc_sha256 = ? and text_sha256 = ?"
_DOCUMENT = "select media_type, page_count from current_documents where doc_sha256 = ?"
_CATALOG = "select * from current_catalog where doc_sha256 = ?"
_LANGUAGE = "select language, share from document_languages where doc_sha256 = ?"


class DescribePlan(Frozen):
    model: ChatModelIdentity
    prompt: str


def documents_to_describe(
    connection: duckdb.DuckDBPyConnection, config: DescribeConfig, *, docs: Sequence[str], every: bool
) -> list[str]:
    rows = connection.execute(_CANDIDATES).fetchall()
    if docs:
        wanted = set(docs)
        return [str(row[0]) for row in rows if str(row[0]) in wanted]
    if every:
        return [str(row[0]) for row in rows]
    required = [index + 1 for index, field in enumerate(_CANDIDATE_COLUMNS) if field in config.require]
    return [str(row[0]) for row in rows if any(not row[index] for index in required)]


class DescribeStage:
    name: ClassVar[str] = "describe"
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = ()
    owns: ClassVar[tuple[str, ...]] = ()

    def __init__(  # noqa: PLR0913
        self,
        config: DescribeConfig,
        *,
        docs: Sequence[str],
        context_tokens: int,
        web_factory: Callable[[], Web],
        client_factory: Callable[[], ChatClient],
        phone_regions: Sequence[str],
        today: date,
    ) -> None:
        self.settings = config
        self.docs = tuple(dict.fromkeys(docs))
        self.config = DescribePlan(model=config.identity, prompt=prompt_id())
        self._context_tokens = context_tokens
        self._regions = tuple(phone_regions)
        self.executor = ExecutorSpec(kind="threads", workers=config.concurrency)
        self._web_factory = web_factory
        self._client_factory = client_factory
        self._today = today
        self._local = threading.local()
        self._lock = threading.Lock()
        self._closers: list[Callable[[], None]] = []

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        if not self.docs:
            return
        texts = dict(ctx.sql().execute(_TEXTS, [list(self.docs)]).fetchall())
        for doc in self.docs:
            if doc in texts:
                yield Unit(key=doc, inputs={"doc_sha256": doc, "text_sha256": texts[doc]})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        stored = ctx.tables.rows("descriptions", DescriptionRow, filter=f"producer = {quote(key)}")
        row = stored[0] if stored else self._describe(unit, key, ctx)
        heads = [HeadUpdate(entity="describe", key=row.doc_sha256, producer=key)]
        return Output(rows={"descriptions": [row]}, heads=heads)

    def close(self) -> None:
        with self._lock:
            closers, self._closers = self._closers, []
            self._local = threading.local()
        for close in closers:
            close()

    def _describe(self, unit: Unit, key: Digest, ctx: StageContext) -> DescriptionRow:
        doc, text_sha256 = str(unit.inputs["doc_sha256"]), str(unit.inputs["text_sha256"])
        connection = ctx.sql()
        if (found := connection.execute(_COMPOSITION, [doc, text_sha256]).fetchone()) is None:
            raise LookupError(f"document {doc} has no current composition of text {text_sha256}")
        composition = Composition(ctx, doc, str(found[0]))
        level = connection.execute(_LEVEL, [doc]).fetchone()
        off = self._web_off(None if level is None else str(level[0]))
        view = self._view(ctx, composition, web_off=off)
        session = DescribeSession(
            view,
            web=None if off else self._per_thread("web", self._web_factory),
            settings=self.settings.web,
            today=self._today,
            phone_regions=self._regions,
        )
        conversation = run_agent(
            self._per_thread("client", self._client_factory),
            model=self.settings.model,
            system=system(self.settings.guidelines),
            task=render(view),
            tools=session.tools(),
            max_turns=self.settings.max_turns,
            max_tokens=self.settings.max_tokens,
            context_tokens=self._context_tokens,
            extra=self.settings.extra,
            stopping=ctx.stopping,
        )
        if (record := session.accepted) is None:
            reason = "; ".join(session.problems) or "the model submitted no record"
            raise InvalidOutputError(f"no metadata accepted within {self.settings.max_turns} turns: {reason}")
        made = step(ctx, self, tool="chaos-to-model", model=self.settings.label)
        return make_object(
            DescriptionRow,
            producer=key,
            lineage=document_lineage(ctx, doc).extend(made),
            doc_sha256=doc,
            text_sha256=text_sha256,
            composition=composition.producer,
            title=record.title,
            creators=record.creators,
            publisher=record.publisher,
            issued=record.issued,
            notes=record.notes,
            model=self.settings.label,
            prompt_id=self.config.prompt,
            web=off is None,
            turns=conversation.turns,
            prompt_tokens=conversation.prompt_tokens,
            completion_tokens=conversation.completion_tokens,
            calls=session.calls,
            sources=session.sources,
        )

    def _web_off(self, level: str | None) -> str | None:
        web = self.settings.web
        if web.search == "off":
            return "web search is off"
        if level is None or level not in web.sensitivity:
            return "its sensitivity does not allow web lookups"
        return None

    def _per_thread[T: ChatClient | Web](self, name: str, factory: Callable[[], T]) -> T:
        made: T | None = getattr(self._local, name, None)
        if made is None:
            made = factory()
            setattr(self._local, name, made)
            with self._lock:
                self._closers.append(made.close)
        return made

    def _view(self, ctx: StageContext, composition: Composition, *, web_off: str | None) -> DocumentView:
        doc, connection = composition.doc_sha256, ctx.sql()
        document = connection.execute(_DOCUMENT, [doc]).fetchone()
        catalogs = table_to_rows(connection.execute(_CATALOG, [doc]).to_arrow_table(), CatalogRow)
        if document is None or not catalogs:
            raise LookupError(f"document {doc} has no current documents or catalog row")
        media_type, page_count = str(document[0]), cast("int | None", document[1])
        language = connection.execute(_LANGUAGE, [doc]).fetchone()
        paths = connection.execute(_PATHS, [doc]).fetchall()
        names = tuple(sorted({unicodedata.normalize("NFC", PurePath(path).name) for (path,) in paths}))
        blocks = composition.blocks
        paginated = page_count is not None or any(block.pages for block in blocks)
        pages = page_texts(blocks, paginated=paginated, page_chars=self.settings.page_chars)
        if paginated and page_count is not None and len(pages) < page_count:
            pages = (*pages, *((("",),) * (page_count - len(pages))))
        return DocumentView(
            media_type=media_type,
            names=names,
            pages=pages,
            paginated=paginated,
            language=None if language is None else str(language[0]),
            language_share=None if language is None else float(language[1]),
            catalog=catalogs[0],
            headings=tuple(section.title for section in composition.sections if section.title),
            web_off=web_off,
        )
