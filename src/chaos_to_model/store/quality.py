from chaos_to_model.store.rows import QualityClassifierRow
from chaos_to_model.store.tables import TableStore, quote


def classifier_named(tables: TableStore, name: str) -> QualityClassifierRow | None:
    found = tables.rows("quality_classifiers", QualityClassifierRow, filter=f"name = {quote(name)}")
    return min(found, key=lambda row: (row.created_at, row.id)) if found else None
