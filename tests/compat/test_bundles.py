# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import BaseModel

from chaos_to_model.config import SigningConfig, WorkspaceConfig
from chaos_to_model.export.bundle import Exporter
from chaos_to_model.export.cards import Manifest
from chaos_to_model.export.records import ExportRecord
from chaos_to_model.export.sets import SetRecord
from chaos_to_model.export.shards import portable_schema
from chaos_to_model.proxy import Proxy

BUNDLES = Path(__file__).parent / "bundles" / "5ad36c7"
PROFILES = ("research", "mlx")
PUBLIC_KEY = BUNDLES / "signing-key.pub"


def _config() -> WorkspaceConfig:
    return WorkspaceConfig(signing=SigningConfig(key=str(PUBLIC_KEY.with_suffix(".pem"))))


@pytest.mark.parametrize("profile", PROFILES)
def test_a_pre_revision_export_verifies(profile: str, tmp_path: Path) -> None:
    verification = Exporter(tmp_path, _config()).verify(BUNDLES / profile, PUBLIC_KEY)
    assert verification.files > 0
    assert (verification.signed_by is not None) == (profile == "research")


@pytest.mark.parametrize("profile", PROFILES)
def test_its_manifest_parses_as_todays(profile: str) -> None:
    manifest = Manifest.model_validate_json((BUNDLES / profile / "manifest.json").read_bytes())
    assert manifest.summary.profile == profile


@pytest.mark.parametrize("profile", PROFILES)
def test_the_proxy_reads_its_training_rows_and_questions(profile: str, tmp_path: Path) -> None:
    export = Proxy(tmp_path, _config())._export(BUNDLES / profile)  # pyright: ignore[reportPrivateUsage]
    assert export.profile == profile
    assert export.train
    assert export.questions


def _within_todays(stored: pa.Schema, model: type[BaseModel]) -> None:
    current = portable_schema(model)
    _fields_within(list(stored), list(current), "")


type _Field = pa.Field[pa.DataType]


def _fields_within(stored: list[_Field], current: list[_Field], at: str) -> None:
    today = {field.name: field for field in current}
    for field in stored:
        name = f"{at}{field.name}"
        assert field.name in today, f"{name} is no longer written"
        assert today[field.name].nullable or not field.nullable, f"{name} may no longer be null"
        _type_within(field.type, today[field.name].type, name)
    for added in sorted(set(today) - {field.name for field in stored}):
        assert today[added].nullable, f"{at}{added} was added since and cannot be null"


def _type_within(stored: pa.DataType, current: pa.DataType, name: str) -> None:
    if pa.types.is_struct(stored) and pa.types.is_struct(current):
        _fields_within(
            [stored.field(i) for i in range(stored.num_fields)],
            [current.field(i) for i in range(current.num_fields)],
            f"{name}.",
        )
    elif pa.types.is_list(stored) and pa.types.is_list(current):
        _type_within(stored.value_type, current.value_type, f"{name}[]")
    else:
        assert stored == current, name


@pytest.mark.parametrize("profile", PROFILES)
def test_its_corpus_rows_read_as_todays_less_what_was_added_since(profile: str) -> None:
    shards = sorted((BUNDLES / profile / "data").glob("*.parquet"))
    assert shards
    for shard in shards:
        _within_todays(pq.read_schema(shard), ExportRecord)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("kind", ["sft", "preference", "rl"])
def test_its_set_sidecars_read_as_todays_less_what_was_added_since(profile: str, kind: str) -> None:
    _within_todays(pq.read_schema(BUNDLES / profile / kind / "meta.parquet"), SetRecord)
