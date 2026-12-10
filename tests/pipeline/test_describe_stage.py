import hashlib
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from chaos_to_model.adapters.web import Web
from chaos_to_model.config import DescribeConfig, DescribeWebConfig, PiiConfig, WorkspaceConfig
from chaos_to_model.core.curation import SensitivityLevel
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.lineage import Lineage, SourceRef
from chaos_to_model.core.metadata import CreatorKind, CreatorRole, MetadataField
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.pipeline.keys import computation_key
from chaos_to_model.pipeline.runner import Runner, RunReport
from chaos_to_model.pipeline.stage import StageContext
from chaos_to_model.stages.describe import DescribeStage, documents_to_describe, prompt
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import (
    CreatorName,
    DescriptionRow,
    FileRow,
    HeadRow,
    LedgerRow,
    SensitivityDecisionRow,
    make_event,
    make_object,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import factories
from tests.curation import Seed, curate, native, paginated, seed_workspace
from tests.describing import (
    AGENT,
    BOOK_RECORD,
    COLOPHON,
    MODEL,
    TITLE_PAGE,
    TODAY,
    Reply,
    anywhere,
    calling,
    html_page,
    searxng,
)
from tests.factories import NOW
from tests.stub_chat import ChatStub, stub_chat
from tests.stub_web import StubSite, stub_web

BOOK = paginated(TITLE_PAGE, COLOPHON)
ESSAY = native(("h1", "On Presses"), "An essay about the presses of the town and the pamphlets they printed.")


SEEDS = {
    "book.pdf": Seed(BOOK, media_type="pdf", route="standard", original=b"%PDF book", page_count=2),
    "essay.html": Seed(ESSAY, media_type="html"),
}


def sight(root: Path, doc: str, path: Path, *, edition: str | None = None) -> None:
    row = make_object(
        FileRow,
        producer=hashlib.sha256(f"{doc}:{path}".encode()).hexdigest(),
        lineage=Lineage(sources=(SourceRef(doc_sha256=doc),), steps=(factories.step("ingest"),)),
        path=str(path),
        size=10,
        mtime_ns="1791382890000000000",
        doc_sha256=doc,
        edition_sha256=edition,
    )
    TableStore(root).insert_if_absent("files", [row])


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    root = tmp_path_factory.mktemp("describe") / "library"
    names = seed_workspace(root, SEEDS)
    for name, doc in names.items():
        sight(root, doc, root / "inbox" / name)
    sight(root, names["book.pdf"], root / "inbox" / "book (edition).pdf", edition="e" * 64)
    assert curate(root, WorkspaceConfig()).exit_code == 0
    return root, names


@pytest.fixture
def root(template: tuple[Path, dict[str, str]], tmp_path: Path) -> Path:
    return shutil.copytree(template[0], tmp_path / "library")


@pytest.fixture
def names(template: tuple[Path, dict[str, str]]) -> dict[str, str]:
    return template[1]


class Model:
    def __init__(self, scripts: Mapping[str, Sequence[Reply]]) -> None:
        self.scripts = scripts

    def __call__(self, request: dict[str, Any]) -> Reply:
        first_line = str(request["messages"][1]["content"]).splitlines()[0]
        name = next(name for name in self.scripts if name in first_line)
        turn = sum(message["role"] == "assistant" for message in request["messages"])
        replies = self.scripts[name]
        return replies[turn] if turn < len(replies) else calling("read_page", {"page": 1})


NOTHING: dict[str, Any] = {"title": None, "creators": [], "publisher": None, "issued": None}


def configured(chat: ChatStub, site: StubSite | None = None, **changes: Any) -> DescribeConfig:
    web = (
        DescribeWebConfig(search="searxng", searxng_url=site.base_url)
        if site
        else DescribeWebConfig(search="off")
    )
    return DescribeConfig(base_url=chat.base_url, model=MODEL, web=web, **changes)


def stage_for(
    config: DescribeConfig, docs: Sequence[str], regions: Sequence[str] = PiiConfig().phone_regions
) -> DescribeStage:
    return DescribeStage(
        config,
        docs=docs,
        context_tokens=config.context_tokens,
        web_factory=lambda: Web(config.web.searxng_url, user_agent=AGENT, allow=anywhere),
        client_factory=lambda: httpx.Client(base_url=f"{config.base_url}/", timeout=10.0),
        phone_regions=regions,
        today=TODAY,
    )


def describe(
    root: Path, config: DescribeConfig, docs: Sequence[str], *, limit: int | None = None
) -> RunReport:
    stage = stage_for(config, docs)
    settings = WorkspaceConfig()
    try:
        return Runner(root, (stage,), settings.runner, collect_fingerprint(settings.readers)).run(limit=limit)
    finally:
        stage.close()


def descriptions(root: Path) -> list[DescriptionRow]:
    found = connect(TableStore(root)).execute("select * from current_descriptions order by doc_sha256")
    return table_to_rows(found.to_arrow_table(), DescriptionRow)


def ledger(root: Path) -> list[LedgerRow]:
    return TableStore(root).rows("ledger", LedgerRow, filter="stage = 'describe'")


def test_a_record_is_described_and_stored(root: Path, names: dict[str, str]) -> None:
    book = names["book.pdf"]
    with stub_web({}) as site:
        base = site.base_url
        site.routes["/search"] = searxng((f"{base}/book", "홍계월전 | 가상출판", "작자 미상 고전소설"))
        site.routes["/book"] = html_page("홍계월전", "<p>발행일 2021년 3월 15일</p>")
        script = [
            calling("web_search", {"query": "홍계월전 김가람"}),
            calling("open_url", {"url": f"{base}/book"}),
            calling("submit", {**BOOK_RECORD, "notes": "The publisher's page agrees."}),
        ]
        with stub_chat(Model({"book.pdf": script}), models=(MODEL,)) as chat:
            report = describe(root, configured(chat, site), [book])
    assert report.exit_code == 0, report
    [row] = descriptions(root)
    assert (row.title, row.publisher, row.issued) == ("홍계월전", "가상출판", "2021-03-15")
    assert row.creators == (CreatorName(name="김가람", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR),)
    assert row.notes == "The publisher's page agrees."
    assert (row.model, row.prompt_id) == ("stub/model@unpinned", prompt.prompt_id())
    assert (row.web, row.turns) == (True, 3)
    assert [(source.ref, source.kind) for source in row.sources] == [("W1", "search"), ("W2", "page")]
    assert [call.tool for call in row.calls] == ["web_search", "open_url", "submit"]
    assert {call.outcome for call in row.calls} == {"ok"}
    assert row.lineage.sources == (SourceRef(doc_sha256=book),)
    assert (row.lineage.steps[-1].op, row.lineage.steps[-1].model) == ("describe", "stub/model@unpinned")
    heads = {(head.entity, head.key): head.producer for head in TableStore(root).rows("heads", HeadRow)}
    assert heads["describe", book] == row.producer
    effective = connect(TableStore(root)).execute(
        "select title, title_source, described_by from document_metadata where doc_sha256 = ?", [book]
    )
    assert effective.fetchone() == ("홍계월전", "model", "stub/model@unpinned")
    dossier = chat.requests[0]["messages"][1]["content"]
    assert dossier.startswith("Document  book.pdf · pdf · 2 pages"), "an edition's name is not the document's"
    assert "Metadata pages  likely: 2" in dossier


def test_selection_incomplete_all_and_docs(tmp_path: Path) -> None:
    def html(title: str | None, author: str | None) -> bytes:
        head = (f"<title>{title}</title>" if title else "") + (
            f'<meta name="author" content="{author}">' if author else ""
        )
        return f"<html><head>{head}</head><body></body></html>".encode()

    prose = "Paragraphs about the presses of the town, long enough to be read."
    seeds = {
        "complete": Seed(native(prose), original=html("On Presses", "Ada Lovelace")),
        "anonymous": Seed(native(prose), original=html("On Ink", None)),
        "headed": Seed(native(("h1", "On Paper"), prose), original=html(None, "Ada Lovelace")),
        "decided": Seed(native(prose), original=html("On Type", None)),
        "cleared": Seed(native(prose), original=html("On Glue", None)),
        "described": Seed(native(prose), original=html("On Lead", None)),
    }
    root = tmp_path / "library"
    names = seed_workspace(root, seeds)
    assert curate(root, WorkspaceConfig()).exit_code == 0
    ada = (CreatorName(name="Ada Lovelace", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR),)
    decided = factories.metadata_decision_row(creators=ada).model_copy(
        update={"doc_sha256": names["decided"]}
    )
    cleared = factories.metadata_decision_row(cleared=(MetadataField.CREATORS,)).model_copy(
        update={"doc_sha256": names["cleared"], "id": "c" * 64}
    )
    tables = TableStore(root)
    tables.insert_if_absent("metadata_decisions", [decided, cleared])
    found = connect(tables).execute(
        "select text_sha256 from current_compositions where doc_sha256 = ?", [names["described"]]
    )
    [(text_sha256,)] = found.fetchall()
    row = factories.description_row(producer="d" * 64, text_sha256=text_sha256)
    tables.insert_if_absent("descriptions", [row.model_copy(update={"doc_sha256": names["described"]})])
    tables.upsert_heads(
        [HeadRow(entity="describe", key=names["described"], producer="d" * 64, run_id="test", updated_at=NOW)]
    )
    connection = connect(tables)
    titled = DescribeConfig(require=(MetadataField.TITLE, MetadataField.CREATORS))
    incomplete = documents_to_describe(connection, titled, docs=(), every=False)
    assert incomplete == sorted(names[name] for name in ("anonymous", "headed", "described")), (
        "a decision, setting or clearing, settles a field; a description does not count"
    )
    every = sorted(names.values())
    assert documents_to_describe(connection, titled, docs=(), every=True) == every
    chosen = [names["complete"], names["anonymous"], "f" * 64]
    assert documents_to_describe(connection, titled, docs=chosen, every=False) == sorted(chosen[:2])


def test_rerun_executes_nothing(root: Path, names: dict[str, str]) -> None:
    with stub_chat(Model({"book.pdf": [calling("submit", BOOK_RECORD)]}), models=(MODEL,)) as chat:
        config = configured(chat)
        assert describe(root, config, [names["book.pdf"]]).stages[0].executed == 1
        again = describe(root, config, [names["book.pdf"]]).stages[0]
        assert (again.executed, again.cached) == (0, 1)
    assert len(chat.requests) == 1


def test_a_stored_description_is_kept_rather_than_described_again(root: Path, names: dict[str, str]) -> None:
    with stub_chat(Model({"book.pdf": [calling("submit", BOOK_RECORD)]}), models=(MODEL,)) as chat:
        config = configured(chat)
        describe(root, config, [names["book.pdf"]])
        [row] = descriptions(root)
        stage = stage_for(config, [names["book.pdf"]])
        ctx = StageContext(root, "again", collect_fingerprint(WorkspaceConfig().readers))
        [unit] = stage.pending(ctx)
        assert stage.run(unit, Digest(row.producer), ctx).rows["descriptions"] == [row]
    assert len(chat.requests) == 1


def test_non_public_document_requests_carry_no_web_tools(root: Path, names: dict[str, str]) -> None:
    personal = make_event(
        SensitivityDecisionRow,
        doc_sha256=names["book.pdf"],
        level=SensitivityLevel.PERSONAL,
        decided_by="test",
        decided_at=NOW,
        note="letters to a friend",
    )
    TableStore(root).insert_if_absent("sensitivity_decisions", [personal])
    scripts = {"book.pdf": [calling("submit", BOOK_RECORD)], "essay.html": [calling("submit", NOTHING)] * 2}
    with stub_web({}) as site, stub_chat(Model(scripts), models=(MODEL,)) as chat:
        report = describe(root, configured(chat, site), [names["book.pdf"], names["essay.html"]])
    assert report.exit_code == 0, report
    book_requests = [r for r in chat.requests if "book.pdf" in r["messages"][1]["content"].splitlines()[0]]
    assert book_requests
    for request in book_requests:
        assert [tool["function"]["name"] for tool in request["tools"]] == ["read_page", "find", "submit"]
    assert "Web  off for this document" in book_requests[0]["messages"][1]["content"]
    essay_tools = [tool["function"]["name"] for tool in chat.requests[-1]["tools"]]
    assert "web_search" in essay_tools
    webs = {row.doc_sha256: row.web for row in descriptions(root)}
    assert webs == {names["book.pdf"]: False, names["essay.html"]: True}


def test_out_of_turns_without_submission_is_invalid_output(root: Path, names: dict[str, str]) -> None:
    script = {"book.pdf": [calling("read_page", {"page": 1}), calling("read_page", {"page": 2})]}
    with stub_chat(Model(script), models=(MODEL,)) as chat:
        config = configured(chat, max_turns=2)
        report = describe(root, config, [names["book.pdf"]])
        assert report.stages[0].failed == 1
        [entry] = ledger(root)
        assert (entry.error_code, entry.retryable) == ("invalid_output", False)
        assert entry.error_message == "no metadata accepted within 2 turns: the model submitted no record"
        assert describe(root, config, [names["book.pdf"]]).stages[0].skipped == 1
    assert descriptions(root) == []


def test_the_key_holds_the_document_the_model_and_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    def key(config: DescribeConfig, regions: tuple[str, ...] = ("KR",)) -> str:
        stage = stage_for(config, (), regions)
        return computation_key(stage.name, stage.version, stage.config, {"doc_sha256": "d" * 64}, {})

    first = key(DescribeConfig())
    tuned = DescribeConfig(max_turns=3, guidelines="Sentence case.", require=(MetadataField.TITLE,))
    assert key(tuned, ("US",)) == first, "limits, house style, and regions are used, not hashed"
    assert key(DescribeConfig(revision="abc123")) != first
    monkeypatch.setattr(prompt, "TASK", "Find the title, then call submit.")
    assert key(DescribeConfig()) != first, "an edit to the prompt re-describes"
