from pathlib import Path

from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.rights import Rights, RightsStatus
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.pipeline.runner import Runner, RunReport
from chaos_to_model.pipeline.stage import ExecutorSpec, Stage
from chaos_to_model.stages.ingest import IngestStage
from chaos_to_model.store.tables import TableStore


def new_workspace(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    TableStore(path).create_all()
    return path


def run(workspace: Path, *stages: Stage, config: WorkspaceConfig | None = None) -> RunReport:
    settings = config or WorkspaceConfig()
    return Runner(workspace, stages, settings.runner, collect_fingerprint(settings.readers)).run()


def ingest(workspace: Path, *roots: Path, config: WorkspaceConfig | None = None) -> RunReport:
    settings = config or WorkspaceConfig()
    stage = IngestStage(settings.ingest, roots, Rights(status=RightsStatus.UNKNOWN), settings.rights)
    return run(workspace, stage, config=settings)


def executed(report: RunReport) -> dict[str, int]:
    return {stage.name: stage.executed for stage in report.stages}


def inline[S: Stage](stage: S) -> S:
    stage.executor = ExecutorSpec()  # pyright: ignore[reportAttributeAccessIssue]
    return stage
