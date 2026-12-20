from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path

from chaos_to_model.adapters.serving import kept, stop_leftovers
from chaos_to_model.config import ExportProfile, WorkspaceConfig, load_config
from chaos_to_model.core.errors import ConfigError, IntegrityError, WorkspaceError
from chaos_to_model.export.bundle import ExportResult, Verification, no_documents_message
from chaos_to_model.pipeline.runner import ProgressCallback, RunReport
from chaos_to_model.workspace import CONFIG_FILE, SigningKey, Status, Workspace, ensure_signing_key

QUICK = "quick"
INTERRUPTED = 130
_UNREMARKABLE = frozenset({".DS_Store"})
_GENERATOR_STEPS = frozenset({"synthesize", "vet"})
_JUDGE_STEPS = frozenset({"questions", "judge"})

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


def _preflight_config(config: WorkspaceConfig, profile: str, *, sandbox: bool) -> WorkspaceConfig:
    if not sandbox:
        config = config.model_copy(update={"sandbox": config.sandbox.model_copy(update={"enabled": False})})
    _known(profile, config.exports)
    if config.exports[profile].judge:
        config.validate_judge_family()
    return config


def _preflight_existing(target: Path, folders: Sequence[Path], profile: str, *, sandbox: bool) -> None:
    config = _preflight_config(load_config(target / CONFIG_FILE), profile, sandbox=sandbox)
    inbox = (target / Path(config.inbox).expanduser()).resolve()
    if skipped := [str(folder) for folder in folders if _unread_paths(folder, target, inbox)]:
        raise ConfigError(
            f"ingest would skip {', '.join(skipped)}: inside the workspace at {target} and outside "
            f"its inbox, {inbox}, as a workspace never ingests itself; move them into the "
            "inbox, or give them a workspace of their own, with c2m -w PATH make"
        )


def _preflight_new(target: Path, folders: Sequence[Path], profile: str, *, here: bool, sandbox: bool) -> None:
    _preflight_config(WorkspaceConfig(), profile, sandbox=sandbox)
    if held := [str(folder) for folder in folders if folder.is_relative_to(target)]:
        raise ConfigError(
            f"a workspace made at {target} would hold {', '.join(held)}, and a workspace never ingests "
            "itself: make it elsewhere, with c2m -w PATH make"
        )
    if holding := [str(folder) for folder in folders if target.is_relative_to(folder)]:
        raise ConfigError(
            f"a workspace made at {target} would sit inside {', '.join(holding)}, the folders it reads: "
            "make it elsewhere, with c2m -w PATH make"
        )
    if here:
        _unclaimed(target)


def preflight_make(
    root: Path,
    paths: Sequence[Path] = (),
    profile: str = QUICK,
    *,
    here: bool = False,
    sandbox: bool = True,
) -> None:
    roots = [Path(path).expanduser() for path in paths]
    if missing := [str(path) for path in roots if not path.exists()]:
        raise ConfigError(f"nothing to make a dataset of at {', '.join(missing)}")
    target = Path(root).expanduser().resolve()
    folders = [path.resolve() for path in roots]
    if (target / CONFIG_FILE).is_file():
        _preflight_existing(target, folders, profile, sandbox=sandbox)
    else:
        _preflight_new(target, folders, profile, here=here, sandbox=sandbox)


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
    preflight_make(root, paths, profile, here=here, sandbox=sandbox)
    roots = [Path(path).expanduser() for path in paths]
    workspace, created = _opened(Path(root).expanduser().resolve(), sandbox=sandbox)
    chosen = workspace.config.exports[profile]
    stop_leftovers(workspace.root)
    actions = plan(workspace, roots, profile, chosen, argv=argv, on_progress=on_progress)
    keep_judge = chosen.questions is not None and chosen.questions.writer == "judge"
    steps, stopped = _run(
        actions,
        workspace.config.runner.circuit_breaker,
        workspace=workspace,
        keep_judge=keep_judge,
    )
    key, export, verification, stopped = (
        (None, None, None, stopped)
        if stopped
        else _exported(workspace, profile, chosen, on_progress=on_progress)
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


def _opened(root: Path, *, sandbox: bool) -> tuple[Workspace, bool]:
    if (root / CONFIG_FILE).is_file():
        return Workspace.open(root, sandbox=sandbox), False
    return Workspace.init(root, sandbox=sandbox), True


def _known(profile: str, exports: Mapping[str, ExportProfile]) -> None:
    if profile not in exports:
        raise ConfigError(f"no export profile {profile!r}; profiles are {', '.join(sorted(exports))}")


def _unread_paths(folder: Path, root: Path, inbox: Path) -> bool:
    return folder.is_relative_to(root) and not (folder.is_relative_to(inbox) or inbox.is_relative_to(folder))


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


def _step_group(name: str, *, keep_judge: bool) -> str | None:
    if name in _GENERATOR_STEPS:
        return "generator"
    if keep_judge and name in _JUDGE_STEPS:
        return "judge"
    return None


def _run(
    actions: Sequence[tuple[str, Action]],
    breaker: int,
    *,
    workspace: Workspace,
    keep_judge: bool = False,
) -> tuple[tuple[Step, ...], str | None]:
    steps: list[Step] = []
    for keeping, group in groupby(actions, key=lambda action: _step_group(action[0], keep_judge=keep_judge)):
        with kept() if keeping is not None else nullcontext():
            for name, action in group:
                if (stopped := _step(name, action, breaker, steps, workspace)) is not None:
                    return tuple(steps), stopped
    return tuple(steps), None


def _tripped_details(workspace: Workspace, tripped: Sequence[str]) -> str:
    failure_details = workspace.status().failure_details
    found = [
        f"{key.split(':', 1)[1]} ({detail})"
        for stage in tripped
        for key, detail in sorted(failure_details.items())
        if key.startswith(f"{stage}:")
    ]
    return "; ".join(found[:2])


def _step(name: str, action: Action, breaker: int, steps: list[Step], workspace: Workspace) -> str | None:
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
        details = _tripped_details(workspace, tripped)
        suffix = f": {details}" if details else ""
        return f"{', '.join(tripped)}: {breaker} transient failures in a row ({why}){suffix}"
    return None


def _exported(
    workspace: Workspace,
    profile: str,
    chosen: ExportProfile,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[SigningKey | None, ExportResult | None, Verification | None, str | None]:
    if workspace.status().accepted == 0:
        return None, None, None, f"export: {no_documents_message(profile)}"
    if on_progress is not None:
        on_progress("export", 0, 1)
    key = ensure_signing_key(workspace.config.signing) if chosen.sign else None
    try:
        exported = workspace.export(profile)
    except (ConfigError, WorkspaceError, IntegrityError) as error:
        return key, None, None, f"export: {error}"
    if on_progress is not None:
        on_progress("export", 1, 1)
        on_progress("verify", 0, 1)
    try:
        verified = workspace.verify_export(exported.path)
    except (ConfigError, IntegrityError) as error:
        return key, exported, None, f"verify: {error}"
    if on_progress is not None:
        on_progress("verify", 1, 1)
    return key, exported, verified, None


__all__ = ["INTERRUPTED", "QUICK", "MakeReport", "Step", "make", "plan", "preflight_make"]
