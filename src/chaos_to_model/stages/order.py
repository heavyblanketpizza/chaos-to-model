from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.rights import Rights, RightsStatus
from chaos_to_model.pipeline.stage import Stage
from chaos_to_model.stages.assets import ExtractAssetsStage
from chaos_to_model.stages.catalog import CatalogStage
from chaos_to_model.stages.cluster import ClusterStage
from chaos_to_model.stages.compose import ComposeStage
from chaos_to_model.stages.escalate import EscalateStage
from chaos_to_model.stages.figures.stage import FigureStage
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.stages.ingest import IngestStage
from chaos_to_model.stages.language import LanguageStage
from chaos_to_model.stages.parse import ParseStage
from chaos_to_model.stages.pii import PiiStage
from chaos_to_model.stages.profile import ProfileStage
from chaos_to_model.stages.quality import QualityScoreStage, QualityStage
from chaos_to_model.stages.screen import ScreenStage
from chaos_to_model.stages.sketch import SketchStage


def build_stages(config: WorkspaceConfig, ingest: IngestStage | None = None) -> list[Stage]:
    return [
        ingest or IngestStage(config.ingest, (), Rights(status=RightsStatus.UNKNOWN), config.rights),
        ProfileStage(config.profile),
        ScreenStage(config.screen),
        ParseStage(config.parse),
        EscalateStage(config.escalate, config.readers, config.parse),
        FlattenStage(),
        ExtractAssetsStage(config.assets),
        FigureStage(config.figures, config.readers),
        ComposeStage(config.compose),
        LanguageStage(config.language),
        PiiStage(config.pii),
        QualityStage(),
        QualityScoreStage(config.quality),
        SketchStage(config.sketch),
        CatalogStage(config.catalog),
        ClusterStage(config.cluster),
    ]
