import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from chaos_to_model.config import (
    ComposeConfig,
    DescriberConfig,
    FiguresConfig,
    ReaderConfig,
    SandboxConfig,
    WorkspaceConfig,
)
from chaos_to_model.core.curation import FigureKind
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.pipeline.runner import Runner, RunReport
from chaos_to_model.pipeline.sandbox import Sandbox
from chaos_to_model.stages.compose import ComposeStage
from chaos_to_model.stages.figures.stage import FigureStage, layout_box
from chaos_to_model.store.rows import FigureReplyRow, FigureRow, GenerationRow, LedgerRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import docs, figures
from tests.curation import Seed, reparse, seed_workspace
from tests.figures import HEIGHT, ILLUSTRATION, WIDTH, Box, Item
from tests.pipeline.helpers import inline, run
from tests.stub_chat import ChatStub, stub_chat
from tests.stub_pages import PagesStub, stub_pages

DESCRIBER, READER = "stub/describer", "stub/paddle-layout"
BELOW: Box = (100.0, 480.0, 500.0, 500.0)
ENGLISH = "Little Bear found a red balloon in the old oak tree. The next morning he showed it to his friends."
KOREAN = (
    "작은 곰은 오래된 참나무 아래에서 빨간 풍선을 찾았습니다. "
    "다음 날 아침 그는 친구들에게 풍선을 보여 주었습니다."
)
CHART = {"kind": "chart", "description": "A bar chart of apples sold each month, rising to April."}
PHOTO = {"kind": "photograph", "description": "A small brown bear sits under an oak tree."}


@contextmanager
def describer(reply: dict[str, str]) -> Generator[ChatStub]:
    with stub_chat(lambda _: {"content": json.dumps(reply, ensure_ascii=False)}, models=[DESCRIBER]) as chat:
        yield chat


def no_blocks(width: int, height: int) -> list[dict[str, Any]]:
    del width, height
    return []


@contextmanager
def chart_reader() -> Generator[PagesStub]:
    with stub_pages(no_blocks, model=READER, regions=lambda _: "Month | Apples\nJan | 12\nFeb | 30") as pages:
        yield pages


def stage(
    chat: ChatStub, pages: PagesStub | None = None, *, enabled: bool = True, **settings: Any
) -> FigureStage:
    readers = (
        {}
        if pages is None
        else {
            "paddleocr-vl": ReaderConfig(kind="layout", base_url=pages.base_url, model=READER, license="MIT")
        }
    )
    config = FiguresConfig(
        enabled=enabled,
        reader="" if pages is None else "paddleocr-vl",
        describer=DescriberConfig(base_url=chat.base_url, model=DESCRIBER),
        **settings,
    )
    return inline(FigureStage(config, readers))


def seeded(
    tmp_path: Path,
    *pages: Sequence[Item],
    original: bytes | None = None,
    media_type: str = "pdf",
    **seed: Any,
) -> Path:
    pdf = original if original is not None else figures.illustrated_pdf(tmp_path / "a.pdf").read_bytes()
    root = tmp_path / "ws"
    document = figures.parsed_pages(*pages)
    seeds = {f"a.{media_type}": Seed(document, media_type, original=pdf, route="standard", **seed)}
    seed_workspace(root, seeds)
    return root


def current(root: Path) -> list[FigureRow]:
    found = connect(TableStore(root)).execute(
        "select * from current_figures order by page_no, anchor, part desc"
    )
    return [FigureRow.model_validate(row) for row in found.to_arrow_table().to_pylist()]


def asked(chat: ChatStub) -> str:
    return str(chat.requests[-1]["messages"][1]["content"][1]["text"])


def test_a_chart_gets_a_description_and_its_data(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, "Figure 1. Apples sold."), ("text", BELOW, ENGLISH)])
    with describer(CHART) as chat, chart_reader() as pages:
        report = run(root, stage(chat, pages))
    assert report.exit_code == 0
    description, data = current(root)
    assert (description.kind, description.part, description.text) == (
        FigureKind.CHART,
        "description",
        CHART["description"],
    )
    assert description.model == f"{DESCRIBER}@unpinned"
    assert (data.part, data.text) == ("data", "| Month | Apples |\n|---|---|\n| Jan | 12 |\n| Feb | 30 |")
    assert (data.model, data.html is not None) == (f"{READER}@unpinned", True)
    assert data.lineage.steps[-1].model == f"{READER}@unpinned"
    assert description.lineage.steps[-1].model == f"{DESCRIBER}@unpinned"
    assert (description.anchor, description.page_no) == ("#/pictures/0", 1)
    assert pages.tasks == ["chart"]
    assert "Figure 1. Apples sold." in asked(chat)
    assert "English" in asked(chat)


def test_a_photograph_is_described_in_its_documents_language(tmp_path: Path) -> None:
    photo = {"kind": "photograph", "description": "참나무 아래에 갈색 곰 한 마리가 앉아 있다."}
    root = seeded(tmp_path, [("picture", ILLUSTRATION, ""), ("text", BELOW, KOREAN)])
    with describer(photo) as chat, chart_reader() as pages:
        run(root, stage(chat, pages))
    [row] = current(root)
    assert (row.kind, row.language, row.text) == (FigureKind.PHOTOGRAPH, "ko", photo["description"])
    assert "Korean" in asked(chat)
    assert pages.tasks == []


def test_a_picture_books_language_is_told_from_the_story_printed_in_its_pictures(tmp_path: Path) -> None:
    photo = {"kind": "illustration", "description": "참나무 아래에 갈색 곰 한 마리가 앉아 있다."}
    root = seeded(tmp_path, [("picture", ILLUSTRATION, ""), ("inside", (120, 170, 480, 196), KOREAN)])
    with describer(photo) as chat:
        run(root, stage(chat))
    [row] = current(root)
    assert row.language == "ko"
    assert "Korean" in asked(chat)


def test_the_text_printed_in_a_picture_is_sent_as_already_transcribed(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, ""), ("inside", (120, 170, 480, 196), "BOOM!")])
    with describer(PHOTO) as chat:
        run(root, stage(chat))
    line = next(line for line in asked(chat).splitlines() if "BOOM!" in line)
    assert "already transcribed" in line


def test_a_description_never_repeats_the_text_printed_in_its_picture(tmp_path: Path) -> None:
    story = "Little Bear found a red balloon."
    root = seeded(tmp_path, [("picture", ILLUSTRATION, ""), ("inside", (120, 170, 480, 196), story)])
    reply = {"kind": "illustration", "description": f'A bear stands under a tree. It reads "{story}"'}
    with describer(reply) as chat:
        run(root, stage(chat))
    [row] = current(root)
    assert row.text == "A bear stands under a tree."


def test_a_diagrams_description_keeps_the_labels_printed_in_it(tmp_path: Path) -> None:
    root = seeded(
        tmp_path,
        [("picture", ILLUSTRATION, ""), ("inside", (120, 170, 300, 196), "Evaporation of the sea")],
    )
    sentence = 'Arrows lead from the sea, labelled "Evaporation of the sea", up to a cloud.'
    with describer({"kind": "diagram", "description": f"The water cycle. {sentence}"}) as chat:
        run(root, stage(chat))
    [row] = current(root)
    assert row.text == f"The water cycle. {sentence}"


def test_a_decoration_gets_no_rows(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, "")])
    with describer({"kind": "decoration", "description": ""}) as chat:
        report = run(root, stage(chat))
    assert (report.stages[0].executed, current(root), len(chat.requests)) == (1, [], 1)


def test_small_pictures_and_furniture_are_no_figures(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", (100, 100, 110, 110), ""), ("furniture", ILLUSTRATION, "")])
    with describer(PHOTO) as chat:
        report = run(root, stage(chat))
    assert (report.stages[0].executed, chat.requests) == (0, [])


def test_a_pdfs_pictures_are_measured_on_the_pages_its_profile_read(tmp_path: Path) -> None:
    small: list[Item] = [("picture", (100, 100, 160, 160), "")]
    root = tmp_path / "ws"
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf").read_bytes()
    seed = Seed(document=figures.parsed_pages(small), media_type="pdf", original=pdf, route="standard")
    names = seed_workspace(root, {"a.pdf": seed})
    narrow = json.loads(figures.parsed_pages(small))
    narrow["pages"]["1"]["size"]["width"] = WIDTH / 2
    reparse(root, names["a.pdf"], json.dumps(narrow), route="standard")
    with describer(PHOTO) as chat:
        report = run(root, stage(chat))
    assert (report.stages[0].executed, chat.requests) == (0, [])


def test_an_images_pictures_are_measured_on_the_page_its_parse_read(tmp_path: Path) -> None:
    picture: list[Item] = [("picture", ILLUSTRATION, "")]
    profiled = json.loads(figures.parsed_pages(picture))
    profiled["pages"]["1"]["size"] = {"width": WIDTH * 72, "height": HEIGHT * 72}
    root = tmp_path / "ws"
    scan = figures.illustrated_png()
    seed = Seed(document=json.dumps(profiled), media_type="png", original=scan, route="standard")
    names = seed_workspace(root, {"scan.png": seed})
    reparse(root, names["scan.png"], figures.parsed_pages(picture), route="standard")
    with describer(PHOTO) as chat:
        run(root, stage(chat))
    assert [row.kind for row in current(root)] == [FigureKind.PHOTOGRAPH]


def test_a_full_bleed_page_is_a_page_figure(tmp_path: Path) -> None:
    bleed = tmp_path / "bleed.pdf"
    story = figures.full_bleed_pdf(bleed)
    root = seeded(tmp_path, [("text", story, ENGLISH)], original=bleed.read_bytes(), image_ratio={1: 1.0})
    with describer(PHOTO) as chat:
        run(root, stage(chat))
    [row] = current(root)
    assert (row.anchor, row.page_no, row.kind) == ("page:1", 1, FigureKind.PHOTOGRAPH)
    assert row.bbox is not None
    assert (row.bbox.r - row.bbox.l) * (row.bbox.b - row.bbox.t) >= 0.5 * WIDTH * HEIGHT
    assert ENGLISH in asked(chat)


def test_a_scanned_page_of_text_is_no_figure(tmp_path: Path) -> None:
    scan = tmp_path / "scan.png"
    lines: list[Item] = [("text", box, "The quick brown fox.") for box in figures.text_scan_png(scan)]
    root = seeded(tmp_path, lines, original=scan.read_bytes(), media_type="png", image_ratio={1: 1.0})
    with describer(PHOTO) as chat:
        report = run(root, stage(chat))
    assert (report.stages[0].executed, chat.requests, current(root)) == (1, [], [])


def described_epub(tmp_path: Path, book: Path, *items: tuple[str, str]) -> tuple[Path, RunReport, ChatStub]:
    root = tmp_path / "ws"
    document = figures.parsed_native(*items)
    seed_workspace(root, {"b.epub": Seed(document=document, media_type="epub", original=book.read_bytes())})
    with describer(PHOTO) as chat:
        return root, run(root, stage(chat)), chat


def test_epub_images_are_their_pictures(tmp_path: Path) -> None:
    art = figures.png(figures.illustration(120, 90))
    book = figures.epub(
        tmp_path / "b.epub",
        ['<p>Once.</p><img src="../images/a.png" alt="A bear"/><p>Then.</p><img src="../images/b.png"/>'],
        {"images/a.png": art, "images/b.png": figures.png(figures.illustration(90, 120))},
    )
    items = (("text", "Once."), ("picture", "A bear"), ("text", "Then."), ("picture", ""))
    root, report, chat = described_epub(tmp_path, book, *items)
    assert report.exit_code == 0
    first, second = current(root)
    assert (first.anchor, first.width, first.height, first.page_no) == ("#/pictures/0", 120, 90, None)
    assert (second.anchor, second.width, second.height) == ("#/pictures/1", 90, 120)
    assert "A bear" in str(chat.requests[0]["messages"][1]["content"][1]["text"])


def test_an_epub_caption_matches_whatever_docling_did_to_its_quotes_and_spaces(tmp_path: Path) -> None:
    art = figures.png(figures.illustration(120, 90))
    page = (
        '<img src="a.png" alt="Bear\u2019s tree\u00a0house"/>'
        '<figure><img src="a.png"/>'
        "<figcaption><b>Figure 2.</b>A bear<br/>by a tree</figcaption></figure>"
    )
    book = figures.epub(tmp_path / "b.epub", [page], {"text/a.png": art})
    captions = ("Bear's tree house", "Figure 2. A bear \ue000 by a tree")
    root, report, _ = described_epub(tmp_path, book, *(("picture", caption) for caption in captions))
    assert (report.exit_code, len(current(root))) == (0, 2)


def test_an_epub_whose_images_do_not_align_fails_with_its_counts(tmp_path: Path) -> None:
    art = figures.png(figures.illustration(120, 90))
    book = figures.epub(tmp_path / "b.epub", ['<img src="a.png"/>' * 3], {"text/a.png": art})
    root, report, chat = described_epub(tmp_path, book, ("picture", ""), ("picture", ""))
    failures = [row for row in TableStore(root).rows("ledger", LedgerRow) if row.status == "failed"]
    assert {row.retryable for row in failures} == {False}
    assert all(
        "3 images" in str(row.error_message) and "2 pictures" in str(row.error_message) for row in failures
    )
    assert (report.stages[0].failed, chat.requests) == (2, [])


def test_one_image_on_many_pages_is_asked_about_once(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf", pages=3).read_bytes()
    root = seeded(tmp_path, *[[("picture", ILLUSTRATION, "")]] * 3, original=pdf)
    with describer(PHOTO) as chat:
        run(root, stage(chat))
    assert len(chat.requests) == 1
    assert [row.page_no for row in current(root)] == [1, 2, 3]


def test_one_image_on_many_pages_is_asked_about_once_in_sandbox_workers(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf", pages=3).read_bytes()
    root = seeded(tmp_path, *[[("picture", ILLUSTRATION, "")]] * 3, original=pdf)
    sandbox = Sandbox(SandboxConfig(enabled=False), (root / "objects", root / "tables"), ())
    with describer(PHOTO) as chat:
        figure_stage = FigureStage(
            FiguresConfig(
                enabled=True, reader="", describer=DescriberConfig(base_url=chat.base_url, model=DESCRIBER)
            ),
            {},
        )
        settings = WorkspaceConfig()
        report = Runner(root, [figure_stage], settings.runner, collect_fingerprint({}), sandbox=sandbox).run()
    assert report.exit_code == 0
    assert len(chat.requests) == 1
    assert [row.page_no for row in current(root)] == [1, 2, 3]


def test_a_reply_is_trusted_only_by_the_document_it_is_about(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    one = figures.illustrated_pdf(tmp_path / "one.pdf").read_bytes()
    two = figures.illustrated_pdf(tmp_path / "two.pdf", pages=2).read_bytes()
    picture: list[Item] = [("picture", ILLUSTRATION, "")]
    seeds = {
        "one.pdf": Seed(
            document=figures.parsed_pages(picture), media_type="pdf", original=one, route="standard"
        ),
        "two.pdf": Seed(
            document=figures.parsed_pages(picture, []), media_type="pdf", original=two, route="standard"
        ),
    }
    names = seed_workspace(root, seeds)
    with describer(PHOTO) as chat:
        run(root, stage(chat))
    assert len(chat.requests) == 2
    replies = TableStore(root).rows("figure_replies", FigureReplyRow)
    assert sorted(reply.doc_sha256 for reply in replies) == sorted(names.values())
    assert TableStore(root).rows("generations", GenerationRow) == []


def test_a_describer_that_is_down_fails_transiently_and_the_run_goes_on(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, ""), ("text", BELOW, ENGLISH)])
    with describer(PHOTO) as chat:
        chat.down()
        report = run(root, stage(chat), inline(ComposeStage(ComposeConfig())))
        figures_report, compose_report = report.stages
        assert (figures_report.failed, figures_report.transient_failed, compose_report.executed) == (1, 1, 1)
        chat.status = None
        again = run(root, stage(chat))
    assert again.stages[0].executed == 1
    assert [row.kind for row in current(root)] == [FigureKind.PHOTOGRAPH]


def test_a_second_run_asks_nothing(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, "")])
    with describer(PHOTO) as chat:
        run(root, stage(chat))
        again = run(root, stage(chat))
    assert (len(chat.requests), again.stages[0].cached, again.stages[0].executed) == (1, 1, 0)


def test_figures_off_have_no_units(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, "")])
    with describer(PHOTO) as chat:
        report = run(root, stage(chat, enabled=False))
    assert (report.stages[0].executed, chat.requests) == (0, [])


def blocks(root: Path) -> list[tuple[str, str, Lineage]]:
    found = connect(TableStore(root)).execute(
        "select label, text, lineage from current_blocks order by block_no"
    )
    return [(label, text, Lineage.model_validate(lineage)) for label, text, lineage in found.fetchall()]


def test_compose_sets_each_figure_where_it_stands(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, "Figure 1. Apples sold."), ("text", BELOW, ENGLISH)])
    with describer(CHART) as chat, chart_reader() as pages:
        run(root, stage(chat, pages), inline(ComposeStage(ComposeConfig())))
    composed = blocks(root)
    assert [(label, text) for label, text, _ in composed] == [
        ("figure", CHART["description"]),
        ("chart", "| Month | Apples |\n|---|---|\n| Jan | 12 |\n| Feb | 30 |"),
        ("caption", "Figure 1. Apples sold."),
        ("text", ENGLISH),
    ]
    described, data = composed[0][2], composed[1][2]
    assert [step.model for step in described.steps if step.model] == [f"{DESCRIBER}@unpinned"]
    assert [step.model for step in data.steps if step.model] == [f"{READER}@unpinned"]


def test_a_figure_described_later_recomposes_its_document(tmp_path: Path) -> None:
    root = seeded(tmp_path, [("picture", ILLUSTRATION, ""), ("text", BELOW, ENGLISH)])
    compose = inline(ComposeStage(ComposeConfig()))
    with describer(PHOTO) as chat:
        chat.down()
        run(root, stage(chat), compose)
        assert [label for label, _, _ in blocks(root)] == ["text"]
        chat.status = None
        report = run(root, stage(chat), compose)
    assert report.stages[1].executed == 1
    assert [label for label, _, _ in blocks(root)] == ["figure", "text"]


def test_a_layout_readers_box_is_read_from_its_parse() -> None:
    found = layout_box(docs.picture_document(), "#/pictures/0")
    assert found is not None
    box, share = found
    assert box == (40.0, 100.0, 560.0, 700.0)
    assert abs(share - (520 * 600) / (600 * 800)) < 1e-9
    assert layout_box(docs.picture_document(), "#/pictures/9") is None
