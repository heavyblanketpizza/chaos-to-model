from collections.abc import Mapping
from contextlib import AbstractContextManager

from chaos_to_model.adapters.serving import Servable, served
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage, Step
from chaos_to_model.pipeline.stage import Stage, StageContext

PROCESS_WORKERS = 4


def serving(servers: Mapping[str, Servable], ctx: StageContext) -> AbstractContextManager[None]:
    return served(servers, ctx.root, stopping=ctx.stopping)


def step(ctx: StageContext, stage: Stage, *, tool: str, model: str | None = None) -> Step:
    return Step(
        op=stage.name,
        op_version=stage.version,
        tool=f"{tool}@{ctx.fingerprint.get(tool, 'unknown')}",
        model=model,
        config_sha256=digest_of(stage.config),
        run_id=ctx.run_id,
    )


def document_lineage(ctx: StageContext, doc_sha256: str) -> Lineage:
    query = "select lineage from current_documents where doc_sha256 = ?"
    missing = f"document {doc_sha256} has no current documents row"
    return Lineage.model_validate(one_value(ctx, query, [doc_sha256], missing))


def page_lineage(ctx: StageContext, doc_sha256: str, page_no: int) -> Lineage:
    query = "select lineage from current_pages where doc_sha256 = ? and page_no = ?"
    missing = f"page {page_no} of {doc_sha256} has no current pages row"
    return Lineage.model_validate(one_value(ctx, query, [doc_sha256, page_no], missing))


def one_value(ctx: StageContext, query: str, parameters: list[object], missing: str) -> object:
    row = ctx.sql().execute(query, parameters).fetchone()
    if row is None:
        raise LookupError(missing)
    return row[0]
