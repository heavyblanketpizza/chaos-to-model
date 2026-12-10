from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chaos_to_model.core.curation import SensitivityLevel
    from chaos_to_model.core.metadata import CreatorKind, CreatorRole, FieldSource, MetadataField
    from chaos_to_model.core.rights import AcquisitionMethod, Rights, RightsStatus
    from chaos_to_model.editions import WriteResult
    from chaos_to_model.export.bundle import ExportResult
    from chaos_to_model.library import Hit, Library, Passage, SearchResult
    from chaos_to_model.metadata_ops import DescribeReport, DocumentMetadata, MetadataReport
    from chaos_to_model.pipeline.runner import RunReport, StageReport
    from chaos_to_model.store.rows import CreatorName
    from chaos_to_model.synthesis.report import RecipeReport, SynthesisReport
    from chaos_to_model.workspace import CorpusReport, Status, Workspace

__version__ = version("chaos-to-model")
_EXPORTS: dict[str, str] = {
    "AcquisitionMethod": "chaos_to_model.core.rights",
    "CorpusReport": "chaos_to_model.workspace",
    "CreatorKind": "chaos_to_model.core.metadata",
    "CreatorName": "chaos_to_model.store.rows",
    "CreatorRole": "chaos_to_model.core.metadata",
    "DescribeReport": "chaos_to_model.metadata_ops",
    "DocumentMetadata": "chaos_to_model.metadata_ops",
    "ExportResult": "chaos_to_model.export.bundle",
    "FieldSource": "chaos_to_model.core.metadata",
    "Hit": "chaos_to_model.library",
    "Library": "chaos_to_model.library",
    "MetadataField": "chaos_to_model.core.metadata",
    "MetadataReport": "chaos_to_model.metadata_ops",
    "Passage": "chaos_to_model.library",
    "RecipeReport": "chaos_to_model.synthesis.report",
    "Rights": "chaos_to_model.core.rights",
    "RightsStatus": "chaos_to_model.core.rights",
    "RunReport": "chaos_to_model.pipeline.runner",
    "SearchResult": "chaos_to_model.library",
    "SensitivityLevel": "chaos_to_model.core.curation",
    "StageReport": "chaos_to_model.pipeline.runner",
    "Status": "chaos_to_model.workspace",
    "SynthesisReport": "chaos_to_model.synthesis.report",
    "Workspace": "chaos_to_model.workspace",
    "WriteResult": "chaos_to_model.editions",
}
__all__ = [
    "AcquisitionMethod",
    "CorpusReport",
    "CreatorKind",
    "CreatorName",
    "CreatorRole",
    "DescribeReport",
    "DocumentMetadata",
    "ExportResult",
    "FieldSource",
    "Hit",
    "Library",
    "MetadataField",
    "MetadataReport",
    "Passage",
    "RecipeReport",
    "Rights",
    "RightsStatus",
    "RunReport",
    "SearchResult",
    "SensitivityLevel",
    "StageReport",
    "Status",
    "SynthesisReport",
    "Workspace",
    "WriteResult",
    "__version__",
]


def __getattr__(name: str) -> object:
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        return getattr(import_module(module_name), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
