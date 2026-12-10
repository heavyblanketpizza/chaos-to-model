from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path

from chaos_to_model.adapters.serving import kept, stop_leftovers
from chaos_to_model.config import ExportProfile, WorkspaceConfig
from chaos_to_model.core.errors import ConfigError, IntegrityError, WorkspaceError
from chaos_to_model.export.bundle import ExportResult, Verification
from chaos_to_model.pipeline.runner import ProgressCallback, RunReport
from chaos_to_model.workspace import CONFIG_FILE, SigningKey, Status, Workspace, ensure_signing_key

QUICK = "quick"
INTERRUPTED = 130
_UNREMARKABLE = frozenset({".DS_Store"})
_GENERATOR_STEPS = frozenset({"synthesize", "vet"})

type Action = Callable[[], RunReport] | str


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    run: RunReport | None = None
    skipped: str | None = None


@dataclass(frozen=True, slots=True)
class MakeReport:
    root: Path
    profile: str
    created: bool
    steps: tuple[Step, ...]
    status: Status
    stopped: str | None = None
    key: SigningKey | None = None
    export: ExportResult | None = None
    verification: Verification | None = None

    @property
    def exit_code(self) -> int:
        runs = [step.run for step in self.steps if step.run is not None]
        if any(run.interrupted for run in runs):
            return INTERRUPTED
        return int(self.stopped is not None or any(run.exit_code for run in runs))


def make(  # noqa: PLR0913
    root: Path,
    paths: Sequence[Path] = (),
    *,
    profile: str = QUICK,
    here: bool = False,
    sandbox: bool = True,
    argv: Sequence[str] = (),
    on_progress: ProgressCallback | None = None,
) -> MakeReport:
    roots = [Path(path).expanduser() for path in paths]
    if missing := [str(path) for path in roots if not path.exists()]:
        raise ConfigError(f"nothing to make a dataset of at {', '.join(missing)}")
    workspace, created = _opened(
        Path(root).expanduser().resolve(), roots, profile, here=here, sandbox=sandbox
    )
    chosen = workspace.config.exports[profile]
    stop_leftovers(workspace.root)
    actions = plan(workspace, roots, profile, chosen, argv=argv, on_progress=on_progress)
    steps, stopped = _run(actions, workspace.config.runner.circuit_breaker)
    key = ensure_signing_key(workspace.config.signing) if stopped is None and chosen.sign else None
    export, verification, stopped = (
        (None, None, stopped) if stopped else _exported(workspace, profile, on_progress=on_progress)
    )
    return MakeReport(
        root=workspace.root,
        profile=profile,
        created=created,
        steps=steps,
        status=workspace.status(),
        stopped=stopped,
        key=key,
        export=export,
        verification=verification,
    )


def plan(  # noqa: PLR0913
    workspace: Workspace,
    paths: Sequence[Path],
    name: str,
    profile: ExportProfile,
    *,
    argv: Sequence[str] = (),
    on_progress: ProgressCallback | None = None,
) -> tuple[tuple[str, Action], ...]:
    def call(method: Callable[..., RunReport], *args: object) -> Callable[[], RunReport]:
        return partial(method, *args, argv=argv, on_progress=on_progress)

    sets, asks = bool(profile.recipes and profile.sets), profile.questions is not None
    pairless = f"profile {name} {'exports no question-answer pairs' if profile.judge else 'applies no judge'}"
    return (
        (
            "ingest",
            call(workspace.ingest, paths) if paths else f"no folder named: run reads {workspace.inbox}",
        ),
        ("run", call(workspace.run)),
        ("synthesize", call(workspace.synthesize) if profile.recipes else f"profile {name} lists no recipes"),
        ("vet", call(workspace.vet) if sets else f"profile {name} exports no question-answer sets"),
        (
            "questions",
            call(workspace.questions) if asks else f"profile {name} names no second question writer",
        ),
        ("judge", call(workspace.judge) if profile.judge and (sets or asks) else pairless),
    )


def _opened(
    root: Path, paths: Sequence[Path], profile: str, *, here: bool, sandbox: bool
) -> tuple[Workspace, bool]:
    folders = [path.resolve() for path in paths]
    if (root / CONFIG_FILE).is_file():
        workspace = Workspace.open(root, sandbox=sandbox)
        _known(profile, workspace.config.exports)
        if skipped := [str(folder) for folder in folders if _unread(folder, workspace)]:
            raise ConfigError(
                f"ingest would skip {', '.join(skipped)}: inside the workspace at {root} and outside "
                f"its inbox, {workspace.inbox}, as a workspace never ingests itself; move them into the "
                "inbox, or give them a workspace of their own, with c2m -w PATH make"
            )
        return workspace, False
    _known(profile, WorkspaceConfig().exports)
    if held := [str(folder) for folder in folders if folder.is_relative_to(root)]:
        raise ConfigError(
            f"a workspace made at {root} would hold {', '.join(held)}, and a workspace never ingests itself: "
            "make it elsewhere, with c2m -w PATH make"
        )
    if holding := [str(folder) for folder in folders if root.is_relative_to(folder)]:
        raise ConfigError(
            f"a workspace made at {root} would sit inside {', '.join(holding)}, the folders it reads: "
            "make it elsewhere, with c2m -w PATH make"
        )
    if here:
        _unclaimed(root)
    return Workspace.init(root, sandbox=sandbox), True


def _known(profile: str, exports: Mapping[str, ExportProfile]) -> None:
    if profile not in exports:
        raise ConfigError(f"no export profile {profile!r}; profiles are {', '.join(sorted(exports))}")


def _unread(folder: Path, workspace: Workspace) -> bool:
    inbox = workspace.inbox
    return folder.is_relative_to(workspace.root) and not (
        folder.is_relative_to(inbox) or inbox.is_relative_to(folder)
    )


def _unclaimed(root: Path) -> None:
    if root == Path.home().resolve():
        raise ConfigError(
            f"c2m make would make a workspace here, in your home folder {root}: name the folder for it, "
            "with c2m -w PATH make, or run it in an empty folder"
        )
    if root.is_dir() and any(entry.name not in _UNREMARKABLE for entry in root.iterdir()):
        raise ConfigError(
            f"c2m make would make a workspace here, in {root}, which holds other files: name the folder "
            "for it, with c2m -w PATH make, or run it in an empty folder"
        )


def _run(actions: Sequence[tuple[str, Action]], breaker: int) -> tuple[tuple[Step, ...], str | None]:
    steps: list[Step] = []
    for keeping, group in groupby(actions, key=lambda action: action[0] in _GENERATOR_STEPS):
        with kept() if keeping else nullcontext():
            for name, action in group:
                if (stopped := _step(name, action, breaker, steps)) is not None:
                    return tuple(steps), stopped
    return tuple(steps), None


def _step(name: str, action: Action, breaker: int, steps: list[Step]) -> str | None:
    if isinstance(action, str):
        steps.append(Step(name, skipped=action))
        return None
    try:
        run = action()
    except (ConfigError, WorkspaceError) as error:
        return f"{name}: {error}"
    steps.append(Step(name, run))
    if run.interrupted:
        return f"{name}: interrupted"
    if tripped := [stage.name for stage in run.stages if stage.tripped]:
        why = "a model server down, or units timing out"
        return f"{', '.join(tripped)}: {breaker} transient failures in a row ({why})"
    return None


def _exported(
    workspace: Workspace,
    profile: str,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[ExportResult | None, Verification | None, str | None]:
    if on_progress is not None:
        on_progress("export", 0, 1)
    try:
        exported = workspace.export(profile)
    except (ConfigError, WorkspaceError, IntegrityError) as error:
        return None, None, f"export: {error}"
    if on_progress is not None:
        on_progress("export", 1, 1)
        on_progress("verify", 0, 1)
    try:
        verified = workspace.verify_export(exported.path)
    except (ConfigError, IntegrityError) as error:
        return exported, None, f"verify: {error}"
    if on_progress is not None:
        on_progress("verify", 1, 1)
    return exported, verified, None


__all__ = ["INTERRUPTED", "QUICK", "MakeReport", "Step", "make", "plan"]
