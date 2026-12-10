from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.rights import (
    ISO_3166_1,
    AcquisitionMethod,
    AcquisitionPath,
    Rights,
    RightsPolicy,
    RightsStatus,
    UseProfile,
    derivative_clause,
    validate_rights,
)

STRICT = RightsPolicy()
KNOWN = [status for status in RightsStatus if status is not RightsStatus.UNKNOWN]


def test_status_is_the_legal_basis_only() -> None:
    statuses = [status.value for status in RightsStatus]
    assert statuses == ["public-domain", "open-license", "licensed", "unknown"]


def test_acquisition_methods_are_the_spec_vocabulary() -> None:
    methods = [method.value for method in AcquisitionMethod]
    assert methods == ["purchase", "license", "download", "own", "other"]


def test_purchased_copy_names_its_replacement() -> None:
    with pytest.raises(ValueError, match="acquisition method 'purchase'"):
        RightsStatus("purchased-copy")
    with pytest.raises(ValidationError, match="acquisition method 'purchase'"):
        Rights.model_validate({"status": "purchased-copy"})


@pytest.mark.parametrize("jurisdiction", ["KR", "US", "GB", "JP", "EU"])
def test_jurisdiction_is_an_assigned_iso_3166_1_code_or_eu(jurisdiction: str) -> None:
    assert Rights(status=RightsStatus.UNKNOWN, jurisdiction=jurisdiction).jurisdiction == jurisdiction


def test_the_code_list_is_iso_3166_1() -> None:
    assert len(ISO_3166_1) == 249
    assert {"KR", "US", "GB", "AX", "SS", "BQ", "CW"} <= ISO_3166_1
    assert not {"UK", "XX", "EU", "XK", "AN"} & ISO_3166_1


@pytest.mark.parametrize("jurisdiction", ["kr", "KOR", "E1", "", "UK", "XX", "AN"])
def test_other_jurisdictions_are_rejected(jurisdiction: str) -> None:
    with pytest.raises(ValidationError, match="jurisdiction"):
        Rights(status=RightsStatus.UNKNOWN, jurisdiction=jurisdiction)


@pytest.mark.parametrize(
    "rights",
    [
        *(Rights(status=status) for status in KNOWN),
        Rights(status=RightsStatus.LICENSED, evidence=""),
        Rights(status=RightsStatus.LICENSED, evidence="   "),
    ],
)
def test_a_known_status_without_evidence_is_refused(rights: Rights) -> None:
    with pytest.raises(ConfigError, match="requires evidence"):
        validate_rights(rights, STRICT)


@pytest.mark.parametrize(
    ("rights", "policy"),
    [
        (Rights(status=RightsStatus.LICENSED, evidence="contract:2026-001"), STRICT),
        (Rights(status=RightsStatus.UNKNOWN), STRICT),
        (Rights(status=RightsStatus.LICENSED), RightsPolicy(require_evidence=False)),
    ],
    ids=["known with evidence", "unknown", "policy off"],
)
def test_rights_that_hold_pass_unchanged(rights: Rights, policy: RightsPolicy) -> None:
    assert validate_rights(rights, policy) is rights


def test_where_a_copy_came_from_and_what_its_rights_cover_are_their_own_facts() -> None:
    rights = Rights.model_validate(
        {"status": "unknown", "acquisition_path": "lawful-scan", "use_profile": "non-competing"}
    )
    assert (rights.acquisition_path, rights.use_profile) == (
        AcquisitionPath.LAWFUL_SCAN,
        UseProfile.NON_COMPETING,
    )
    assert Rights(status=RightsStatus.UNKNOWN).acquisition_path is None
    with pytest.raises(ValidationError):
        Rights.model_validate({"status": "unknown", "acquisition_path": "library"})


def test_a_destruction_time_without_an_offset_is_utc() -> None:
    naive = Rights.model_validate({"status": "unknown", "destroyed_at": "2026-11-05T09:30:00"})
    assert naive.destroyed_at == datetime(2026, 11, 5, 9, 30, tzinfo=UTC)
    seoul = Rights.model_validate({"status": "unknown", "destroyed_at": "2026-11-05T18:30:00+09:00"})
    assert seoul.destroyed_at == datetime(2026, 11, 5, 18, 30, tzinfo=timezone(timedelta(hours=9)))
    assert seoul.destroyed_at == naive.destroyed_at


def test_a_derivative_clause_is_known_for_permissive_licenses_and_model_terms_only() -> None:
    assert derivative_clause("Apache-2.0") is False, "Gemma 4 is Apache-2.0"
    assert derivative_clause("MIT") is False
    assert derivative_clause("LicenseRef-Gemma-Terms-of-Use") is True, "Gemma before 4"
    assert derivative_clause("LicenseRef-Llama-3.1-Community") is True
    assert derivative_clause("LicenseRef-Something-Else") is None
    assert derivative_clause(None) is None
