import sys
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, cast, runtime_checkable

import click
import typer
from pydantic import ValidationError
from typer.core import TyperCommand, TyperGroup

from chaos_to_model.cli import opening, render
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.curation import SensitivityLevel
from chaos_to_model.core.errors import ConfigError, IntegrityError, WorkspaceError
from chaos_to_model.core.metadata import CreatorKind, CreatorRole, MetadataField
from chaos_to_model.core.rights import (
    RETIRED_STATUSES,
    AcquisitionMethod,
    AcquisitionPath,
    Rights,
    RightsStatus,
    UseProfile,
)

if TYPE_CHECKING:
    from chaos_to_model.cli.deck.session import BrowseRequest as CassetteBrowseRequest
    from chaos_to_model.cli.deck.session import PostVerifyFactory
    from chaos_to_model.cli.deck.verify_scene import VerifyState
    from chaos_to_model.editions import WriteResult
    from chaos_to_model.make import MakeReport
    from chaos_to_model.pipeline.runner import RunReport
    from chaos_to_model.store.rows import CreatorName
    from chaos_to_model.workspace import DeckSnapshot, Workspace

USAGE_ERROR = 2
_INTERRUPTED = 130
_DEFAULT_K = 10
_QUICK = "quick"
_PAGE_DPI = 150.0
_DOCUMENT_DPI = 100.0
_BARE = "chaos_to_model.bare"


class _FrontDoor(TyperGroup):
    """The `c2m` group, which greets a terminal before its help: with the opening when run bare."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:  # noqa: ANN401
        ctx.meta[_BARE] = not args
        return super().parse_args(ctx, args)

    def format_help(self, ctx: Any, formatter: Any) -> None:  # noqa: ANN401
        opening.greet(render.out, front_door=ctx.meta.get(_BARE, False))
        super().format_help(ctx, formatter)


class _SubcommandHelp(TyperCommand):
    """A subcommand that prints the one-line Signal Deck mark above its help on a terminal."""

    def format_help(self, ctx: Any, formatter: Any) -> None:  # noqa: ANN401
        opening.greet(render.out, front_door=False)
        super().format_help(ctx, formatter)


class _SubgroupHelp(TyperGroup):
    """A subcommand group that prints the one-line Signal Deck mark above its help on a terminal."""

    def format_help(self, ctx: Any, formatter: Any) -> None:  # noqa: ANN401
        opening.greet(render.out, front_door=False)
        super().format_help(ctx, formatter)


class _Typer(typer.Typer):
    """A Typer application whose subcommands default to `_SubcommandHelp`."""

    def command[F: Callable[..., Any]](  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        name: str | None = None,
        *,
        cls: type[TyperCommand] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> Callable[[F], F]:
        return cast("Callable[[F], F]", super().command(name, cls=cls or _SubcommandHelp, **kwargs))


app = _Typer(
    name="c2m",
    help="Turn a messy folder of documents into lineage-carrying tables, locally.",
    cls=_FrontDoor,
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
rights_app = _Typer(help="Assert what you may do with a document.", cls=_SubgroupHelp, no_args_is_help=True)
review_app = _Typer(help="Settle pages whose OCR readers disagreed.", cls=_SubgroupHelp, no_args_is_help=True)
sensitivity_app = _Typer(help="Decide how private a document is.", cls=_SubgroupHelp, no_args_is_help=True)
metadata_app = _Typer(
    help="Find documents' titles, creators, publishers, and dates; correct them; write them into the PDFs.",
    cls=_SubgroupHelp,
    no_args_is_help=True,
)
app.add_typer(rights_app, name="rights")
app.add_typer(review_app, name="review")
app.add_typer(sensitivity_app, name="sensitivity")
quality_app = _Typer(
    help="Score chunks by how much they teach: label a sample with the generator, then train a classifier.",
    cls=_SubgroupHelp,
    no_args_is_help=True,
)
app.add_typer(metadata_app, name="metadata")
app.add_typer(quality_app, name="quality")


@contextmanager
def _aborts() -> Generator[None]:
    try:
        yield
    except (KeyboardInterrupt, click.Abort, typer.Abort):
        render.error("aborted; finished batches are saved, and the next run resumes")
        raise typer.Exit(_INTERRUPTED) from None


_STATUSES = ", ".join(status.value for status in RightsStatus)
_JURISDICTION_HELP = "Where the status was determined: an ISO 3166-1 alpha-2 code, or EU."
_METHOD_HELP = "How the copy was obtained: " + ", ".join(method.value for method in AcquisitionMethod) + "."
_PATH_HELP = (
    "Where the copy came from, whether a source entitled to give it: "
    + ", ".join(path.value for path in AcquisitionPath)
    + "."
)
_USE_HELP = "Which uses the status covers: " + ", ".join(use.value for use in UseProfile) + "."
_DESTROYED_HELP = (
    "When the copy was destroyed (ISO 8601, UTC if no offset): it is never exported again, whatever a later "
    "assertion says."
)
_DOC_HELP = "The document's SHA-256, or a unique prefix of it."
_DOCS_HELP = "Documents, by SHA-256 or a unique prefix."
_RetryFailed = Annotated[bool, typer.Option("--retry-failed", help="Retry permanently failed units.")]


def _legal_basis(option: str) -> Callable[[str], RightsStatus]:
    def parse(value: str) -> RightsStatus:
        try:
            return RightsStatus(value)
        except ValueError as error:
            method = RETIRED_STATUSES.get(value)
            flags = "" if method is None else f" ({option} unknown --acquisition-method {method.value})"
            raise typer.BadParameter(f"{error}{flags}") from None

    return parse


def _assertion(**fields: object) -> Rights:
    try:
        return Rights.model_validate(fields)
    except ValidationError as error:
        raise ConfigError(
            "; ".join(f"{issue['loc'][0]}: {issue['msg']}" for issue in error.errors())
        ) from None


def parse_creator(value: str) -> "CreatorName":
    from chaos_to_model.store.rows import CreatorName  # noqa: PLC0415

    name, *rest = (part.strip() for part in value.split("|"))
    if len(rest) > _CREATOR_PARTS:
        raise ConfigError(f"--creator takes NAME[|kind[|role]], got {value!r}")
    kind, role = (*rest, "", "")[:_CREATOR_PARTS]
    if kind and kind not in set(CreatorKind):
        raise ConfigError(f"--creator {value!r}: kind {kind!r} is not one of {', '.join(CreatorKind)}")
    if role and role not in set(CreatorRole):
        raise ConfigError(f"--creator {value!r}: role {role!r} is not one of {', '.join(CreatorRole)}")
    return CreatorName(
        name=name, kind=CreatorKind(kind or CreatorKind.PERSON), role=CreatorRole(role or CreatorRole.AUTHOR)
    )


_CREATOR_PARTS = 2


@contextmanager
def _usage_errors() -> Generator[None]:
    import duckdb  # noqa: PLC0415

    try:
        yield
    except (ConfigError, WorkspaceError, duckdb.Error) as error:
        render.error(str(error))
        raise typer.Exit(USAGE_ERROR) from None


@contextmanager
def _integrity() -> Generator[None]:
    try:
        yield
    except IntegrityError as error:
        render.error(str(error))
        raise typer.Exit(1) from None


@dataclass(frozen=True, slots=True)
class _Options:
    workspace: Path | None
    sandbox: bool


def _options(ctx: typer.Context) -> _Options:
    return ctx.obj


def _workspace(ctx: typer.Context) -> "Workspace":
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    options = _options(ctx)
    if options.workspace is not None:
        return Workspace.open(options.workspace, sandbox=options.sandbox)
    return Workspace.find(Path.cwd(), sandbox=options.sandbox)


def _settings(ctx: typer.Context) -> WorkspaceConfig:
    try:
        return _workspace(ctx).config
    except WorkspaceError:
        if _options(ctx).workspace is not None:
            raise
        return WorkspaceConfig()


@runtime_checkable
class _SessionOutcomeSink(Protocol):
    def mark_settled(
        self,
        export_id: str = "",
        *,
        can_show_rows: bool = False,
        can_verify_export: bool = False,
    ) -> None: ...

    def mark_failed(self, detail: str) -> None: ...


def _make_succeeded(report: "MakeReport") -> bool:
    return report.exit_code == 0 and not any(
        step.run is not None and step.run.interrupted for step in report.steps
    )


def _notify_make_outcome(
    on_progress: Callable[[str, int, int], None],
    report: "MakeReport",
    *,
    can_show_rows: bool,
    can_verify_export: bool = True,
) -> None:
    if not isinstance(on_progress, _SessionOutcomeSink):
        return
    if _make_succeeded(report):
        export_id = report.export.export_id if report.export is not None else ""
        on_progress.mark_settled(
            export_id=export_id,
            can_show_rows=can_show_rows,
            can_verify_export=can_verify_export and report.export is not None,
        )
    elif report.exit_code != _INTERRUPTED:
        on_progress.mark_failed(report.stopped or "pipeline step failed")


def _failed_stage_detail(report: "RunReport") -> str:
    parts: list[str] = []
    for stage in report.stages:
        if stage.tripped:
            parts.append(f"{stage.name} tripped")
        elif stage.failed:
            parts.append(f"{stage.name} ({stage.failed} failed)")
    return ", ".join(parts) if parts else "pipeline step failed"


def _notify_run_outcome(
    on_progress: Callable[[str, int, int], None],
    report: "RunReport",
) -> None:
    if not isinstance(on_progress, _SessionOutcomeSink):
        return
    if report.exit_code == 1 and not report.interrupted:
        on_progress.mark_failed(_failed_stage_detail(report))


def _load_workspace_verify_state(
    workspace: "Workspace",
    *,
    export_dir: Path | None = None,
    interactive: bool = False,
    can_return_to_cassette: bool = False,
    can_return_to_show: bool = False,
) -> "VerifyState | None":
    import duckdb  # noqa: PLC0415

    from chaos_to_model.cli.deck.verify_scene import build_verify_state  # noqa: PLC0415

    try:
        target = export_dir or workspace.latest_export_path()
        if target is None:
            return None
        audit = workspace.audit_export(target)
        status = workspace.status()
    except (IntegrityError, ConfigError, WorkspaceError, OSError, duckdb.Error):
        return None
    return build_verify_state(
        audit,
        status=status,
        workspace_label=workspace.root.name,
        interactive=interactive,
        can_return_to_cassette=can_return_to_cassette,
        can_return_to_show=can_return_to_show,
    )


def _safe_latest_export_path(workspace: "Workspace") -> Path | None:
    import duckdb  # noqa: PLC0415

    try:
        return workspace.latest_export_path()
    except (ConfigError, WorkspaceError, OSError, duckdb.Error):
        return None


def _build_make_browse_request(
    root: Path,
    *,
    sandbox: bool,
    load_verify: "PostVerifyFactory | None" = None,
) -> "CassetteBrowseRequest | None":
    from chaos_to_model.cli.deck.session import BrowseRequest as CassetteBrowseRequest  # noqa: PLC0415
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    workspace = Workspace.open(root, sandbox=sandbox)
    first_id = workspace.first_browse_row_id()
    if first_id is None:
        return None

    def render_page(snap: "DeckSnapshot", mw: int, mh: int) -> bytes | None:
        return workspace.deck_page_png(snap, max_width=mw, max_height=mh)

    def render_crop(snap: "DeckSnapshot", mw: int, mh: int) -> bytes | None:
        return workspace.deck_crop_png(snap, max_width=mw, max_height=mh)

    def inspect_current(snap: "DeckSnapshot") -> str | None:
        if not snap.doc_sha256:
            return None
        written = workspace.inspect_page(snap.doc_sha256, snap.page_no)
        typer.launch(str(written.html))
        return str(written.html)

    return CassetteBrowseRequest(
        load_ids=workspace.deck_row_ids,
        load_snapshot=workspace.deck_snapshot,
        render_page=render_page,
        render_crop=render_crop,
        initial_id=first_id,
        inline_images=None,
        on_inspect=inspect_current,
        load_verify=load_verify,
    )


def _open_post_make_browser(
    root: Path,
    *,
    sandbox: bool,
    export_dir: Path | None = None,
) -> None:
    from chaos_to_model.cli import deck  # noqa: PLC0415
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    if not deck.can_browse_interactive(render.out):
        return
    workspace = Workspace.open(root, sandbox=sandbox)
    first_id = workspace.first_browse_row_id()
    if first_id is None:
        return
    snapshot = workspace.deck_snapshot(first_id)

    def media(snap: "DeckSnapshot", kind: Literal["page", "crop"], mw: int, mh: int) -> bytes | None:
        if kind == "page":
            return workspace.deck_page_png(snap, max_width=mw, max_height=mh)
        return workspace.deck_crop_png(snap, max_width=mw, max_height=mh)

    def inspect_current(snap: "DeckSnapshot") -> str | None:
        if not snap.doc_sha256:
            return None
        written = workspace.inspect_page(snap.doc_sha256, snap.page_no)
        typer.launch(str(written.html))
        return str(written.html)

    verify_target = export_dir or _safe_latest_export_path(workspace)

    def load_verify() -> "VerifyState | None":
        return _load_workspace_verify_state(
            workspace,
            export_dir=verify_target,
            interactive=True,
            can_return_to_show=True,
        )

    deck.browse_show(
        deck.BrowseRequest(
            snapshot=snapshot,
            console=render.out,
            row_ids=workspace.deck_row_ids(snapshot.table),
            load_snapshot=workspace.deck_snapshot,
            media=media,
            on_inspect=inspect_current,
            load_verify=load_verify if verify_target is not None else None,
        ),
        alt_screen=True,
        manage_alt_screen=True,
    )


def _units[T](
    ctx: typer.Context,
    step: Callable[..., "RunReport"],
    then: Callable[["Workspace"], T],
    retry_failed: bool,
    limit: int | None,
    *,
    command: str = "c2m pipeline",
) -> "tuple[RunReport, T]":
    options = _options(ctx)
    with _aborts(), _usage_errors():
        workspace = _workspace(ctx)
        with render.progress(
            command=command,
            workspace_root=workspace.root,
            sandbox=options.sandbox,
        ) as progress:
            report = step(
                workspace, retry_failed=retry_failed, limit=limit, argv=sys.argv, on_progress=progress
            )
            _notify_run_outcome(progress, report)
            return report, then(workspace)


def _version(value: bool) -> None:
    if value:
        render.out.print(f"c2m {version('chaos-to-model')}")
        raise typer.Exit


@app.callback()
def _root(
    ctx: typer.Context,
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="The workspace; default: the nearest one above here."),
    ] = None,
    no_sandbox: Annotated[
        bool,
        typer.Option(
            "--no-sandbox", help="Parse documents unconfined, to tell a sandbox denial from a parser failure."
        ),
    ] = False,
    show_version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Print the version and exit.")
    ] = False,
) -> None:
    ctx.obj = _Options(workspace=workspace, sandbox=not no_sandbox)


@app.command()
def init(
    ctx: typer.Context,
    directory: Annotated[Path | None, typer.Argument(help="Where to create the workspace.")] = None,
) -> None:
    """Create a workspace: configuration, store, and empty tables."""
    options = _options(ctx)
    with _usage_errors():
        if (
            directory is not None
            and options.workspace is not None
            and directory.expanduser().resolve() != options.workspace.expanduser().resolve()
        ):
            raise ConfigError("pass either --workspace or a directory to init, not both")
        target = directory if directory is not None else (options.workspace or Path())
        from chaos_to_model.workspace import Workspace  # noqa: PLC0415

        workspace = Workspace.init(target)
    render.out.print(f"Initialized a c2m workspace at {workspace.root}", markup=False)
    if workspace.root == Path.cwd().resolve():
        render.out.print(
            f"Put documents in {workspace.inbox}, then run `c2m make` (or `c2m doctor` to check models).",
            markup=False,
        )
    else:
        render.out.print(
            f"Put documents in {workspace.inbox}, then run `c2m -w {workspace.root} make` "
            f"(or `c2m -w {workspace.root} doctor` to check models).",
            markup=False,
        )


@app.command()
def ingest(
    ctx: typer.Context,
    paths: Annotated[
        list[Path] | None, typer.Argument(help="Files and folders to ingest; the inbox by default.")
    ] = None,
    rights: Annotated[
        RightsStatus,
        typer.Option(
            parser=_legal_basis("--rights"),
            metavar="STATUS",
            help=f"Rights of newly seen documents: {_STATUSES}.",
        ),
    ] = RightsStatus.UNKNOWN,
    license: Annotated[str | None, typer.Option(help="SPDX license expression.")] = None,
    jurisdiction: Annotated[str | None, typer.Option(help=_JURISDICTION_HELP)] = None,
    acquisition_method: Annotated[AcquisitionMethod | None, typer.Option(help=_METHOD_HELP)] = None,
    acquisition_path: Annotated[AcquisitionPath | None, typer.Option(help=_PATH_HELP)] = None,
    use_profile: Annotated[UseProfile | None, typer.Option(help=_USE_HELP)] = None,
    acquisition: Annotated[str | None, typer.Option(help="How the files were obtained, in detail.")] = None,
    evidence: Annotated[str | None, typer.Option(help="What supports the rights status.")] = None,
    note: Annotated[str | None, typer.Option(help="Anything else worth recording.")] = None,
) -> None:
    """Bring files into the workspace: hash, store, sniff, and triage them."""
    with _usage_errors():
        assertion = _assertion(
            status=rights,
            license=license,
            jurisdiction=jurisdiction,
            acquisition_method=acquisition_method,
            acquisition_path=acquisition_path,
            use_profile=use_profile,
            acquisition=acquisition,
            evidence=evidence,
            note=note,
        )
    options = _options(ctx)
    with _aborts(), _usage_errors():
        workspace = _workspace(ctx)
        with render.progress(
            command="c2m ingest",
            workspace_root=workspace.root,
            input_paths=paths or (),
            sandbox=options.sandbox,
        ) as on_progress:
            run = workspace.ingest(paths or (), assertion, argv=sys.argv, on_progress=on_progress)
            _notify_run_outcome(on_progress, run)
    render.report(run)
    raise typer.Exit(run.exit_code)


@app.command()
def run(
    ctx: typer.Context,
    until: Annotated[str | None, typer.Option(help="Stop after this stage.")] = None,
    only: Annotated[str | None, typer.Option(help="Run just this stage.")] = None,
    retry_failed: _RetryFailed = False,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Execute at most this many units per stage.")
    ] = None,
) -> None:
    """Run the pipeline: parse every document, curate and index it. Finished work is never repeated."""
    options = _options(ctx)
    with _aborts(), _usage_errors():
        workspace = _workspace(ctx)
        with render.progress(
            command="c2m run",
            workspace_root=workspace.root,
            sandbox=options.sandbox,
        ) as on_progress:
            report = workspace.run(
                until=until,
                only=only,
                retry_failed=retry_failed,
                limit=limit,
                argv=sys.argv,
                on_progress=on_progress,
            )
            _notify_run_outcome(on_progress, report)
    render.report(report)
    raise typer.Exit(report.exit_code)


@app.command()
def synthesize(
    ctx: typer.Context,
    retry_failed: _RetryFailed = False,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Generate for at most this many units; passages are always cut.")
    ] = None,
) -> None:
    """Cut the recipes' passages, then generate from them with the local model. Work is never repeated."""
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    report, unlisted = _units(
        ctx,
        Workspace.synthesize,
        lambda workspace: workspace.config.unlisted_recipes,
        retry_failed,
        limit,
        command="c2m synthesize",
    )
    render.report(report)
    render.unlisted(unlisted)
    raise typer.Exit(report.exit_code)


@app.command()
def questions(
    ctx: typer.Context,
    retry_failed: _RetryFailed = False,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Write for at most this many passages; passages are always cut.")
    ] = None,
) -> None:
    """Have each profile's second question writer ask of its held-out works. Work is never repeated."""
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    report, _ = _units(ctx, Workspace.questions, lambda _: None, retry_failed, limit, command="c2m questions")
    render.report(report)
    raise typer.Exit(report.exit_code)


@app.command()
def judge(
    ctx: typer.Context,
    retry_failed: _RetryFailed = False,
    limit: Annotated[int | None, typer.Option(min=1, help="Grade at most this many pairs.")] = None,
) -> None:
    """Grade every accepted question-answer pair against its evidence with the judge model."""
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    report, graded = _units(
        ctx, Workspace.judge, Workspace.judge_report, retry_failed, limit, command="c2m judge"
    )
    render.report(report)
    render.judge(graded)
    raise typer.Exit(report.exit_code)


@app.command()
def vet(
    ctx: typer.Context,
    retry_failed: _RetryFailed = False,
    limit: Annotated[int | None, typer.Option(min=1, help="Ask at most this many checks.")] = None,
) -> None:
    """Vet pairs with the generator: trivial, evidence/visual/prose necessity, and difficulty band."""
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    report, vetted = _units(ctx, Workspace.vet, Workspace.vet_report, retry_failed, limit, command="c2m vet")
    render.report(report)
    render.vetted(vetted)
    raise typer.Exit(report.exit_code)


@quality_app.command("label")
def quality_label(
    ctx: typer.Context,
    retry_failed: _RetryFailed = False,
    limit: Annotated[int | None, typer.Option(min=1, help="Ask about at most this many chunks.")] = None,
) -> None:
    """Ask the generator to score a sample of chunks on the quality rubric, 0 to 5, once each."""
    from chaos_to_model.workspace import Workspace  # noqa: PLC0415

    report, labels = _units(
        ctx,
        Workspace.label_quality,
        Workspace.quality_labels,
        retry_failed,
        limit,
        command="c2m quality label",
    )
    render.report(report)
    render.quality_labels(labels)
    raise typer.Exit(report.exit_code)


@quality_app.command("train")
def quality_train(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The new classifier's name; a name is never reused.")],
) -> None:
    """Fit a classifier to the generator's labels, measure it on held-out documents, and store it."""
    with _usage_errors():
        record = _workspace(ctx).train_quality(name)
    render.quality_classifier(record)


@quality_app.command("classifiers")
def quality_classifiers(ctx: typer.Context) -> None:
    """List the stored quality classifiers and how each agreed with labels it did not see."""
    with _usage_errors():
        found = _workspace(ctx).quality_classifiers()
    for record in found:
        render.quality_classifier(record, hint=False)
    if not found:
        render.out.print("No quality classifier is stored: see `c2m quality label` and `c2m quality train`.")


_LABELS = {"y": True, "n": False, "s": None}
_QUIT = "q"


@app.command()
def calibrate(
    ctx: typer.Context,
    limit: Annotated[int | None, typer.Option(min=1, help="Label at most this many pairs now.")] = None,
    open_assets: Annotated[
        bool, typer.Option("--open", help="Open attached figure images for each pair.")
    ] = False,
) -> None:
    """Label question-answer pairs by the judge's own rubric, so the judge can be measured against you."""
    with _aborts():
        with _usage_errors():
            workspace = _workspace(ctx)
            queue = workspace.calibration_queue()[:limit]
            report = workspace.judge_report()
        labelled, languages = report.labels, Counter(report.labelled_languages)
        if queue:
            render.rubric()
        else:
            render.out.print("No accepted question-answer pair awaits a label.")
        for found in queue:
            with _usage_errors():
                assets = workspace.pair_assets(found)
            render.pair(
                found,
                labelled=labelled,
                needed=report.gate.min_labels,
                in_language=languages[found.language],
                per_language=report.gate.per_language_labels,
                assets=assets,
            )
            if open_assets:
                for asset in assets:
                    if asset.path is not None:
                        typer.launch(str(asset.path))
            correct = typer.prompt("Correct?", type=click.Choice([*_LABELS, _QUIT]), show_choices=True)
            if correct == _QUIT:
                break
            answer = (
                "n"
                if _LABELS[correct] is False
                else typer.prompt("Supported?", type=click.Choice([*_LABELS, _QUIT]), show_choices=True)
            )
            if answer == _QUIT:
                break
            with _usage_errors():
                workspace.label(found.id, supported=_LABELS[answer], correct=_LABELS[correct])
            decisive = _LABELS[answer] is not None
            labelled += decisive
            languages[found.language] += decisive
        with _usage_errors():
            render.judge(workspace.judge_report())


@app.command()
def status(
    ctx: typer.Context,
    failures: Annotated[bool, typer.Option("--failures", help="Break failures down by error code.")] = False,
    throughput: Annotated[
        bool, typer.Option("--throughput", help="Pages per hour per stage and route.")
    ] = False,
    check: Annotated[
        bool, typer.Option("--check", help="Count outstanding work; exit 1 unless everything is settled.")
    ] = False,
    corpus: Annotated[
        bool, typer.Option("--corpus", help="Languages, duplicates, personal data, quality, and rights.")
    ] = False,
    synthesis: Annotated[
        bool, typer.Option("--synthesis", help="Per recipe: what was made, accepted, rejected, and spent.")
    ] = False,
    metadata: Annotated[
        bool,
        typer.Option("--metadata", help="Per field, where values came from; descriptions and files written."),
    ] = False,
    judge: Annotated[
        bool, typer.Option("--judge", help="The judge's progress, and how far it agrees with your labels.")
    ] = False,
    vet: Annotated[
        bool,
        typer.Option(
            "--vet",
            help="Vetting verdicts: trivial, evidence/visual/prose necessity, and difficulty band.",
        ),
    ] = False,
) -> None:
    """Show what the workspace holds and how the pipeline stands."""
    with _usage_errors():
        workspace = _workspace(ctx)
        snapshot = workspace.status(outstanding=check)
        report = workspace.corpus() if corpus else None
        made = workspace.synthesis_report() if synthesis else None
        found = workspace.metadata_report() if metadata else None
        graded = workspace.judge_report() if judge else None
        vetted = workspace.vet_report() if vet else None
    render.status(snapshot, failures=failures, throughput=throughput)
    if report is not None:
        render.corpus(report)
    if made is not None:
        render.synthesis(made)
    if found is not None:
        render.metadata(found)
    if graded is not None:
        render.judge(graded)
    if vetted is not None:
        render.vetted(vetted)
    if check and not snapshot.settled:
        raise typer.Exit(1)


def _resolve_show_ident(workspace: "Workspace", ident: str | None, *, interactive: bool) -> str:
    if ident is not None:
        return ident
    if not interactive:
        raise ConfigError("pass a row id or prefix, or use `c2m show -i` to browse")
    found = workspace.first_browse_row_id()
    if found is None:
        raise WorkspaceError("no rows to browse yet; run `c2m run` first")
    return found


@app.command()
def show(
    ctx: typer.Context,
    ident: Annotated[
        str | None,
        typer.Argument(help="A row id, unique prefix, or document SHA-256 (optional with -i)."),
    ] = None,
    use_deck: Annotated[
        bool | None,
        typer.Option(
            "--deck/--plain",
            help="Show Grand Signal Deck Live (default on terminals >= 80 cols) or classic plain text.",
        ),
    ] = None,
    still: Annotated[
        bool, typer.Option("--still", help="Render the Signal Deck immediately at rest, without motion.")
    ] = False,
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive",
            "-i",
            help="Browse rows interactively (j/k next/prev, i inline/ssh, e inspect, v verify, q quit).",
        ),
    ] = False,
    images: Annotated[
        bool | None,
        typer.Option(
            "--images/--no-images",
            help="Force or disable Kitty/iTerm2 inline page and figure PNGs (auto-detected by default).",
        ),
    ] = None,
) -> None:
    """Show one row with its Signal Deck provenance view, lineage, source file, and rights."""
    with _usage_errors():
        if use_deck is False and interactive:
            raise ConfigError("pass either --plain or --interactive, not both")
        if ident is None and not interactive:
            raise ConfigError("pass a row id or prefix, or use `c2m show -i` to browse")
        from chaos_to_model.cli import deck  # noqa: PLC0415

        workspace = _workspace(ctx)
        target = _resolve_show_ident(workspace, ident, interactive=interactive)
        plain_interactive = (
            interactive
            and use_deck is not True
            and (not render.out.is_terminal or deck.deck_mode() in ("off", "plain"))
        )
        if plain_interactive or (not interactive and not deck.can_show_deck(render.out, force=use_deck)):
            render.show(workspace.show(target))
            return
        snapshot = workspace.deck_snapshot(target)

        def media(snap: "DeckSnapshot", kind: Literal["page", "crop"], mw: int, mh: int) -> bytes | None:
            if kind == "page":
                return workspace.deck_page_png(snap, max_width=mw, max_height=mh)
            return workspace.deck_crop_png(snap, max_width=mw, max_height=mh)

        if interactive:

            def inspect_current(snap: "DeckSnapshot") -> str | None:
                if not snap.doc_sha256:
                    return None
                written = workspace.inspect_page(snap.doc_sha256, snap.page_no)
                typer.launch(str(written.html))
                return str(written.html)

            latest_export = _safe_latest_export_path(workspace)

            def load_verify() -> "VerifyState | None":
                return _load_workspace_verify_state(
                    workspace,
                    export_dir=latest_export,
                    interactive=True,
                    can_return_to_show=True,
                )

            request: deck.ShowRequest | deck.BrowseRequest = deck.BrowseRequest(
                snapshot=snapshot,
                console=render.out,
                row_ids=workspace.deck_row_ids(snapshot.table),
                load_snapshot=workspace.deck_snapshot,
                still=still,
                images=images,
                media=media,
                on_inspect=inspect_current,
                load_verify=load_verify if latest_export is not None else None,
            )
        else:
            request = deck.ShowRequest(
                snapshot=snapshot,
                console=render.out,
                still=still,
                images=images,
                media=media,
            )
        deck.perform_show(request)


@app.command()
def search(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="What to look for, in words the documents would use.")],
    k: Annotated[int, typer.Option("-k", min=1, help="Chunks to show at most.")] = _DEFAULT_K,
) -> None:
    """Find the chunks that match a query, best first, each with its document and page."""
    with _usage_errors():
        result = _workspace(ctx).library(render.indexing).search(query, k)
    render.search(result)


@app.command()
def sql(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="SQL over t_<table> and the current_* views.")],
    max_rows: Annotated[int, typer.Option(min=1, help="Rows to print at most.")] = 100,
) -> None:
    """Query the workspace with DuckDB."""
    with _usage_errors():
        relation = _workspace(ctx).sql(query)
        if relation is None:  # pyright: ignore[reportUnnecessaryComparison]
            return
        records = relation.fetchmany(max_rows + 1)
        render.rows(relation.columns, records[:max_rows], more=len(records) > max_rows)


@app.command()
def export(
    ctx: typer.Context,
    profile: Annotated[
        str, typer.Argument(help="An export profile from c2m.toml, such as public or research.")
    ],
    out: Annotated[
        Path | None, typer.Option(help="Where exports go; default: the workspace's exports folder.")
    ] = None,
) -> None:
    """Write a dataset: Parquet, a Croissant card, a dataset card, a disclosure, and a signature."""
    with _aborts(), _usage_errors(), _integrity():
        result = _workspace(ctx).export(profile, out=out)
    render.exported(result)


@app.command("make")
def make_(
    ctx: typer.Context,
    folders: Annotated[
        list[Path] | None,
        typer.Argument(help="Folders and files to make a dataset of; the inbox by default."),
    ] = None,
    profile: Annotated[
        str, typer.Option(help="The export profile; quick needs no labels and no rights evidence.")
    ] = _QUICK,
    show: Annotated[
        bool | None,
        typer.Option(
            "--show/--no-show",
            help="Open the Signal Deck per-page browser after a successful fullscreen run.",
        ),
    ] = None,
) -> None:
    """Take folders to a verified dataset: ingest, run, synthesize, vet, judge, export. Reruns resume."""
    from chaos_to_model.make import make, preflight_make  # noqa: PLC0415
    from chaos_to_model.workspace import nearest  # noqa: PLC0415

    options = _options(ctx)
    found = options.workspace or nearest(Path.cwd())
    target_root = found or Path.cwd()
    outcome: list[MakeReport] = []
    shown_in_session = [False]
    out_is_tty = render.out.is_terminal
    allow_post_show = show is True or (show is None and out_is_tty)
    allow_post_verify = show is True or out_is_tty

    def _post_verify() -> "VerifyState | None":
        if not outcome or not _make_succeeded(outcome[0]) or outcome[0].export is None:
            return None
        from chaos_to_model.workspace import Workspace  # noqa: PLC0415

        workspace = Workspace.open(outcome[0].root, sandbox=options.sandbox)
        return _load_workspace_verify_state(
            workspace,
            export_dir=outcome[0].export.path,
            interactive=True,
            can_return_to_cassette=True,
            can_return_to_show=allow_post_show,
        )

    def _post_show() -> "CassetteBrowseRequest | None":
        if not outcome or not _make_succeeded(outcome[0]):
            return None
        has_export = outcome[0].export is not None
        req = _build_make_browse_request(
            outcome[0].root,
            sandbox=options.sandbox,
            load_verify=_post_verify if has_export else None,
        )
        if req is not None:
            shown_in_session[0] = True
        return req

    with _aborts(), _usage_errors():
        preflight_make(
            target_root,
            folders or (),
            profile,
            here=found is None,
            sandbox=options.sandbox,
        )
        with render.progress(
            command=f"c2m make --profile {profile}",
            workspace_root=target_root,
            input_paths=folders or (),
            profile=profile,
            sandbox=options.sandbox,
            post_show=_post_show if allow_post_show else None,
            post_verify=_post_verify if allow_post_verify else None,
        ) as on_progress:
            report = make(
                target_root,
                folders or (),
                profile=profile,
                here=found is None,
                sandbox=options.sandbox,
                argv=sys.argv,
                on_progress=on_progress,
            )
            outcome.append(report)
            _notify_make_outcome(
                on_progress,
                report,
                can_show_rows=allow_post_show,
                can_verify_export=allow_post_verify,
            )
    render.made(report)
    if show is True and not shown_in_session[0] and _make_succeeded(report):
        _open_post_make_browser(
            report.root,
            sandbox=options.sandbox,
            export_dir=report.export.path if report.export is not None else None,
        )
    raise typer.Exit(report.exit_code)


@app.command()
def verify(
    ctx: typer.Context,
    directory: Annotated[Path, typer.Argument(help="An export's directory.")],
    public_key: Annotated[
        Path | None, typer.Option(help="The signer's public key; default: this workspace's.")
    ] = None,
    use_deck: Annotated[
        bool | None,
        typer.Option(
            "--deck/--plain",
            help=(
                "Show the Signal Deck Verify & Audit console "
                "(default on terminals >= 80 cols) or classic plain text."
            ),
        ),
    ] = None,
    still: Annotated[
        bool,
        typer.Option(
            "--still", help="Render the Verify & Audit console immediately at rest, without motion."
        ),
    ] = False,
) -> None:
    """Check that an export is exactly what was written and signed."""
    from chaos_to_model.cli import deck  # noqa: PLC0415
    from chaos_to_model.export.bundle import Exporter  # noqa: PLC0415

    with _usage_errors(), _integrity():
        workspace: Workspace | None
        try:
            workspace = _workspace(ctx)
        except WorkspaceError:
            if _options(ctx).workspace is not None:
                raise
            workspace = None
        target = directory.expanduser()
        key = None if public_key is None else public_key.expanduser()
        if not deck.can_show_deck(render.out, force=use_deck):
            result = (
                workspace.verify_export(target, public_key=key)
                if workspace is not None
                else Exporter(target, WorkspaceConfig()).verify(target, key)
            )
            render.verified(directory, result)
            return
        audit = (
            workspace.audit_export(target, public_key=key)
            if workspace is not None
            else Exporter(target, WorkspaceConfig()).audit(target, key)
        )
        import duckdb  # noqa: PLC0415

        status = None
        if workspace is not None:
            try:
                status = workspace.status()
            except (ConfigError, WorkspaceError, OSError, duckdb.Error):
                status = None
        verify_state = deck.build_verify_state(
            audit,
            status=status,
            workspace_label=(
                workspace.root.name if workspace is not None else (directory.name or target.resolve().name)
            ),
        )
        deck.play_verify(deck.VerifyRequest(state=verify_state, console=render.out, still=still))


@app.command()
def proxy(
    ctx: typer.Context,
    directory: Annotated[Path, typer.Argument(help="An export's directory.")],
    other: Annotated[Path | None, typer.Argument(help="A second export, compared against the first.")] = None,
) -> None:
    r"""Tune the \[proxy] student on an export's sft set, score it on held-out works; or compare two."""
    options = _options(ctx)
    exports = [directory] if other is None else [directory, other]
    with _aborts(), _usage_errors(), _integrity():
        workspace = _workspace(ctx)
        with render.progress(
            command="c2m proxy",
            workspace_root=workspace.root,
            sandbox=options.sandbox,
        ) as on_progress:
            report = workspace.proxy(exports, on_progress=on_progress)
    render.proxy(report)


@app.command("proxy-arms")
def proxy_arms(
    ctx: typer.Context,
    figure: Annotated[Path, typer.Argument(help="Export directory for the figure-crop arm.")],
    caption: Annotated[Path, typer.Argument(help="Export directory for the caption-only arm.")],
    page: Annotated[Path, typer.Argument(help="Export directory for the full-page arm.")],
    metric: Annotated[
        Literal["exact", "contains", "loglik"],
        typer.Option(help="Score metric to compare across arms: exact, contains, or loglik."),
    ] = "exact",
    baseline: Annotated[
        Literal["caption", "figure", "page"],
        typer.Option(help="Baseline arm to compare the other arms against: caption, figure, or page."),
    ] = "caption",
) -> None:
    """Compare three representation arms (figure, caption, page) on shared held-out questions."""
    options = _options(ctx)
    with _aborts(), _usage_errors(), _integrity():
        workspace = _workspace(ctx)
        with render.progress(
            command="c2m proxy-arms",
            workspace_root=workspace.root,
            sandbox=options.sandbox,
        ) as on_progress:
            report = workspace.compare_arms(
                figure, caption, page, metric=metric, baseline=baseline, on_progress=on_progress
            )
    render.proxy(report)


@app.command("serve-embeddings")
def serve_embeddings(ctx: typer.Context) -> None:
    r"""Serve \[decontamination.embedding] at base_url with MLX (Apple Silicon or Linux), until Ctrl-C."""
    with _usage_errors():
        config = _settings(ctx).decontamination.embedding
        from chaos_to_model.adapters.accelerators import mlx_backend  # noqa: PLC0415
        from chaos_to_model.workspace import embedding_server  # noqa: PLC0415

        ok, _detail = mlx_backend()
        if ok:
            render.out.print(f"Loading {config.label}", markup=False)
        server = embedding_server(config)
    with server:
        render.out.print(f"Serving {config.model} at {server.url}; Ctrl-C stops it.", markup=False)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            render.out.print("Stopped.")


@app.command()
def keygen(
    ctx: typer.Context,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing key.")] = False,
) -> None:
    """Create the key pair exports are signed with, at the signing key c2m.toml names (else the default)."""
    with _usage_errors():
        from chaos_to_model.workspace import generate_signing_key  # noqa: PLC0415

        key = generate_signing_key(_settings(ctx).signing, force=force)
    render.keygen(key)


@app.command()
def maintain(ctx: typer.Context) -> None:
    """Compact the tables, remove versions older than a week, and bring the search index up to date."""
    with _usage_errors():
        _workspace(ctx).maintain()
    render.out.print("Tables compacted; the search index is up to date.")


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check the machine, workspace, readers, and generator, and the optional judge, describe, and search."""
    with _usage_errors():
        results = _workspace(ctx).doctor()
    render.checks(results)
    if not all(check.ok or check.optional for check in results):
        raise typer.Exit(1)


@rights_app.command("set")
def rights_set(
    ctx: typer.Context,
    doc: Annotated[str, typer.Argument(help=_DOC_HELP)],
    status: Annotated[
        RightsStatus,
        typer.Option(
            parser=_legal_basis("--status"),
            metavar="STATUS",
            help=f"The legal basis: {_STATUSES}.",
        ),
    ],
    license: Annotated[str | None, typer.Option(help="SPDX license expression.")] = None,
    jurisdiction: Annotated[str | None, typer.Option(help=_JURISDICTION_HELP)] = None,
    acquisition_method: Annotated[AcquisitionMethod | None, typer.Option(help=_METHOD_HELP)] = None,
    acquisition_path: Annotated[AcquisitionPath | None, typer.Option(help=_PATH_HELP)] = None,
    use_profile: Annotated[UseProfile | None, typer.Option(help=_USE_HELP)] = None,
    destroyed_at: Annotated[str | None, typer.Option(help=_DESTROYED_HELP)] = None,
    acquisition: Annotated[str | None, typer.Option(help="How the document was obtained, in detail.")] = None,
    evidence: Annotated[str | None, typer.Option(help="What supports the status.")] = None,
    note: Annotated[str | None, typer.Option(help="Anything else worth recording.")] = None,
) -> None:
    """Append a rights assertion; the latest one is the document's rights."""
    with _usage_errors():
        assertion = _assertion(
            status=status,
            license=license,
            jurisdiction=jurisdiction,
            acquisition_method=acquisition_method,
            acquisition_path=acquisition_path,
            use_profile=use_profile,
            destroyed_at=destroyed_at,
            acquisition=acquisition,
            evidence=evidence,
            note=note,
        )
        workspace = _workspace(ctx)
        full = workspace.expand(doc)
        workspace.set_rights(full, assertion)
    render.out.print(f"Rights of {full} are now {status.value}.")


@sensitivity_app.command("set")
def sensitivity_set(
    ctx: typer.Context,
    doc: Annotated[str, typer.Argument(help=_DOC_HELP)],
    level: Annotated[SensitivityLevel, typer.Option(help="public, personal, or private.")],
    note: Annotated[str, typer.Option(help="Why: a decision without a reason cannot be reviewed.")],
) -> None:
    """Record a human decision about how private a document is; it overrides the personal-data verdict."""
    with _usage_errors():
        workspace = _workspace(ctx)
        full = workspace.expand(doc)
        workspace.set_sensitivity(full, level, note=note)
    render.out.print(f"Sensitivity of {full} is now {level.value}.")


@review_app.command("list")
def review_list(ctx: typer.Context) -> None:
    """Pages whose readers disagreed and that no one has settled yet."""
    with _usage_errors():
        items = _workspace(ctx).review_queue()
    render.review_queue(items)


@review_app.command("resolve")
def review_resolve(
    ctx: typer.Context,
    target: Annotated[
        str, typer.Argument(help="DOC:PAGE as `c2m review list` shows it; DOC may be a prefix.")
    ],
    pick: Annotated[str, typer.Option(help="The reader whose reading is right: base or a reader name.")],
    note: Annotated[str | None, typer.Option(help="Why.")] = None,
) -> None:
    """Choose the right reading for a page."""
    prefix, _, page = target.rpartition(":")
    with _usage_errors():
        if not prefix or not page.isdigit():
            raise ConfigError(f"expected DOC:PAGE, got {target!r}")
        workspace = _workspace(ctx)
        doc = workspace.expand(prefix)
        workspace.resolve_review(doc, int(page), pick, note=note)
    render.out.print(f"Page {page} of {doc[:12]} now reads from {pick}.", markup=False)


@app.command("inspect")
def inspect_(
    ctx: typer.Context,
    document: Annotated[str, typer.Argument(help=_DOC_HELP)],
    page: Annotated[
        int | None, typer.Argument(help="One page to inspect; without one, the whole document is walked.")
    ] = None,
    dpi: Annotated[
        float | None,
        typer.Option(
            min=18,
            max=600,
            help=f"The resolution PDF pages are rendered at; default {_PAGE_DPI:g} for a page, "
            f"{_DOCUMENT_DPI:g} for a document. Image documents show their own pixels.",
        ),
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Where to write the view; default: inspect/<doc>/ in the workspace.")
    ] = None,
    open_view: Annotated[bool, typer.Option("--open", help="Open the view in a browser.")] = False,
) -> None:
    """Check a parse by eye: a page's element boxes beside its text, or the whole document chunk by chunk."""
    options = _options(ctx)
    with _aborts(), _usage_errors():
        workspace = _workspace(ctx)
        if page is None:
            with render.progress(
                command="c2m inspect",
                workspace_root=workspace.root,
                sandbox=options.sandbox,
            ) as update:
                written = workspace.inspect_document(
                    document,
                    dpi=dpi or _DOCUMENT_DPI,
                    out=out,
                    on_progress=lambda done, total: update("pages", done, total),
                )
            render.inspected_document(written)
        else:
            written = workspace.inspect_page(document, page, dpi=dpi or _PAGE_DPI, out=out)
            render.inspected_page(written)
    if open_view:
        typer.launch(str(written.html))


@metadata_app.command("describe")
def metadata_describe(
    ctx: typer.Context,
    docs: Annotated[
        list[str] | None,
        typer.Argument(help=f"{_DOCS_HELP} Default: those whose files lack a required field."),
    ] = None,
    every: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Take complete documents too; a description is reused until text, model, or prompt change.",
        ),
    ] = False,
    limit: Annotated[int | None, typer.Option(min=1, help="Describe at most this many documents.")] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Retry documents whose description failed for good.")
    ] = False,
    no_write: Annotated[
        bool, typer.Option("--no-write", help="Describe without rewriting the PDFs.")
    ] = False,
) -> None:
    """Have the local model find documents' metadata, then rewrite their PDFs in the inbox with it."""
    options = _options(ctx)
    with _aborts(), _usage_errors():
        workspace = _workspace(ctx)
        with render.progress(
            command="c2m metadata describe",
            workspace_root=workspace.root,
            sandbox=options.sandbox,
        ) as on_progress:
            report = workspace.describe(
                docs or (),
                every=every,
                limit=limit,
                retry_failed=retry_failed,
                write=not no_write,
                argv=sys.argv,
                on_progress=on_progress,
            )
            _notify_run_outcome(on_progress, report.run)
            if (
                report.run.exit_code == 0
                and report.exit_code == 1
                and isinstance(on_progress, _SessionOutcomeSink)
            ):
                on_progress.mark_failed("metadata write skipped")
            named = [workspace.expand(doc) for doc in docs or ()]
    render.report(report.run)
    if not no_write:
        _written(report.writes, named, bare=None)
    raise typer.Exit(report.exit_code)


@metadata_app.command("set")
def metadata_set(
    ctx: typer.Context,
    doc: Annotated[str, typer.Argument(help=_DOC_HELP)],
    note: Annotated[str, typer.Option(help="Why: a decision without a reason cannot be reviewed.")],
    title: Annotated[str | None, typer.Option(help="The title, with its subtitle.")] = None,
    creator: Annotated[
        list[str] | None,
        typer.Option(
            "--creator",
            help='A creator: "NAME", "NAME|kind", or "NAME|kind|role". The kind is person (the default) or '
            "organization; the role author (the default), editor, translator, illustrator, or contributor. "
            "Repeat it; giving any decides the whole list.",
        ),
    ] = None,
    publisher: Annotated[str | None, typer.Option(help="The publisher or issuing organization.")] = None,
    issued: Annotated[str | None, typer.Option(help="The date issued: YYYY, YYYY-MM, or YYYY-MM-DD.")] = None,
    clear: Annotated[
        list[MetadataField] | None, typer.Option("--clear", help="A field decided absent; repeat it.")
    ] = None,
    no_write: Annotated[bool, typer.Option("--no-write", help="Record without rewriting the PDFs.")] = False,
) -> None:
    """Correct a document's metadata, saying why; then rewrite its PDFs in the inbox."""
    with _aborts(), _usage_errors():
        creators = None if creator is None else [parse_creator(value) for value in creator]
        workspace = _workspace(ctx)
        full = workspace.expand(doc)
        results = workspace.set_metadata(
            full,
            title=title,
            creators=creators,
            publisher=publisher,
            issued=issued,
            clear=clear or (),
            note=note,
            write=not no_write,
        )
    render.out.print(f"Recorded the decision on {full[:12]}.")
    if not no_write:
        _written(results, [full], bare=None)
    from chaos_to_model.metadata_ops import write_exit_code  # noqa: PLC0415

    raise typer.Exit(write_exit_code(results))


@metadata_app.command("write")
def metadata_write(
    ctx: typer.Context,
    docs: Annotated[list[str] | None, typer.Argument(help=f"{_DOCS_HELP} Default: all that need it.")] = None,
) -> None:
    """Bring the inbox PDFs in line with the effective metadata; naming a document undoes its restore."""
    from chaos_to_model.metadata_ops import write_exit_code  # noqa: PLC0415

    with _aborts(), _usage_errors():
        workspace = _workspace(ctx)
        named = [workspace.expand(doc) for doc in docs or ()]
        results = workspace.write_metadata(named)
    _written(results, named, bare="Nothing to write.")
    raise typer.Exit(write_exit_code(results))


@metadata_app.command("restore")
def metadata_restore(
    ctx: typer.Context,
    docs: Annotated[list[str] | None, typer.Argument(help=_DOCS_HELP)] = None,
    every: Annotated[bool, typer.Option("--all", help="Restore every file c2m wrote.")] = False,
) -> None:
    """Put the original bytes back; later describes leave the files alone until a document is named."""
    from chaos_to_model.metadata_ops import write_exit_code  # noqa: PLC0415

    with _aborts(), _usage_errors():
        workspace = _workspace(ctx)
        results = workspace.restore_metadata(docs or (), every=every)
        named = [workspace.expand(doc) for doc in docs or ()]
    _written(results, named, bare="Nothing to restore.", verb="restore")
    raise typer.Exit(write_exit_code(results))


def _written(
    results: Sequence["WriteResult"], named: Sequence[str], *, bare: str | None, verb: str = "write"
) -> None:
    render.writes(results)
    found = {result.doc_sha256 for result in results}
    for doc in dict.fromkeys(named):
        if doc not in found:
            render.out.print(f"nothing to {verb} for {doc[:12]}")
    if not results and not named and bare is not None:
        render.out.print(bare)


_OPENING_HELP = (
    "Play the opening: CHAOS to MODEL comes out of static and locks into focus.\n\n"
    "Bare c2m plays it above its help. There, C2M_OPENING=static prints it at rest instead, "
    "and C2M_OPENING=off leaves it out."
)


@app.command("opening", help=_OPENING_HELP)
@app.command("banner", hidden=True, help=_OPENING_HELP)
def _opening(
    still: Annotated[bool, typer.Option("--still", help="Print it at rest, without the motion.")] = False,
    seed: Annotated[
        int | None,
        typer.Option(help="Which way CHAOS falls into place; a different one each time by default."),
    ] = None,
) -> None:
    opening.perform(render.out, seed=seed, still=still)


def main() -> None:
    app()
