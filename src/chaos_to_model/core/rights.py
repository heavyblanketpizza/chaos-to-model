from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated

from pydantic import BeforeValidator, field_validator

from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.model import Frozen

ISO_3166_1 = frozenset({
    "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT", "AU", "AW", "AX", "AZ", "BA",
    "BB", "BD", "BE", "BF", "BG", "BH", "BI", "BJ", "BL", "BM", "BN", "BO", "BQ", "BR", "BS", "BT", "BV",
    "BW", "BY", "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN", "CO", "CR", "CU",
    "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM", "DO", "DZ", "EC", "EE", "EG", "EH", "ER", "ES",
    "ET", "FI", "FJ", "FK", "FM", "FO", "FR", "GA", "GB", "GD", "GE", "GF", "GG", "GH", "GI", "GL", "GM",
    "GN", "GP", "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK", "HM", "HN", "HR", "HT", "HU", "ID", "IE",
    "IL", "IM", "IN", "IO", "IQ", "IR", "IS", "IT", "JE", "JM", "JO", "JP", "KE", "KG", "KH", "KI", "KM",
    "KN", "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC", "LI", "LK", "LR", "LS", "LT", "LU", "LV", "LY",
    "MA", "MC", "MD", "ME", "MF", "MG", "MH", "MK", "ML", "MM", "MN", "MO", "MP", "MQ", "MR", "MS", "MT",
    "MU", "MV", "MW", "MX", "MY", "MZ", "NA", "NC", "NE", "NF", "NG", "NI", "NL", "NO", "NP", "NR", "NU",
    "NZ", "OM", "PA", "PE", "PF", "PG", "PH", "PK", "PL", "PM", "PN", "PR", "PS", "PT", "PW", "PY", "QA",
    "RE", "RO", "RS", "RU", "RW", "SA", "SB", "SC", "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL", "SM",
    "SN", "SO", "SR", "SS", "ST", "SV", "SX", "SY", "SZ", "TC", "TD", "TF", "TG", "TH", "TJ", "TK", "TL",
    "TM", "TN", "TO", "TR", "TT", "TV", "TW", "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC", "VE",
    "VG", "VI", "VN", "VU", "WF", "WS", "YE", "YT", "ZA", "ZM", "ZW",
})  # fmt: skip
_EUROPEAN_UNION = "EU"


class AcquisitionMethod(StrEnum):
    PURCHASE = "purchase"
    LICENSE = "license"
    DOWNLOAD = "download"
    OWN = "own"
    OTHER = "other"


class AcquisitionPath(StrEnum):
    RIGHTSHOLDER = "rightsholder"
    LAWFUL_SCAN = "lawful-scan"
    PUBLIC_SOURCE = "public-source"
    WEB_CRAWL = "web-crawl"
    USER_CREATED = "user-created"
    UNAUTHORIZED = "unauthorized"


class UseProfile(StrEnum):
    ANY = "any"
    NON_COMPETING = "non-competing"
    RESEARCH = "research"


RETIRED_STATUSES: Mapping[str, AcquisitionMethod] = MappingProxyType(
    {"purchased-copy": AcquisitionMethod.PURCHASE}
)


class RightsStatus(StrEnum):
    PUBLIC_DOMAIN = "public-domain"
    OPEN_LICENSE = "open-license"
    LICENSED = "licensed"
    UNKNOWN = "unknown"

    @classmethod
    def _missing_(cls, value: object) -> None:
        if isinstance(value, str) and (method := RETIRED_STATUSES.get(value)) is not None:
            raise ValueError(
                f"{value!r} is no longer a rights status: how a copy was obtained is not a legal basis, "
                f"so such a copy is status 'unknown' with acquisition method {method.value!r}; "
                "use 'unknown' instead"
            )


def _status(value: object) -> RightsStatus:
    return RightsStatus(value)


type LegalBasis = Annotated[RightsStatus, BeforeValidator(_status)]


class Rights(Frozen):
    status: LegalBasis
    license: str | None = None
    jurisdiction: str | None = None
    acquisition_method: AcquisitionMethod | None = None
    acquisition: str | None = None
    evidence: str | None = None
    note: str | None = None
    acquisition_path: AcquisitionPath | None = None
    use_profile: UseProfile | None = None
    destroyed_at: datetime | None = None

    @field_validator("destroyed_at")
    @classmethod
    def _utc(cls, value: datetime | None) -> datetime | None:
        return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value

    @field_validator("jurisdiction")
    @classmethod
    def _jurisdiction(cls, value: str | None) -> str | None:
        if value is not None and value not in ISO_3166_1 and value != _EUROPEAN_UNION:
            raise ValueError(
                f"jurisdiction must be an assigned ISO 3166-1 alpha-2 code (the United Kingdom is GB) or EU, "
                f"got {value!r}"
            )
        return value


_PERMISSIVE = frozenset(
    {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "CC-BY-4.0", "Unlicense"}
)
_DERIVATIVE_TERMS = ("gemma", "llama")


def derivative_clause(license_id: str | None) -> bool | None:
    if license_id is None:
        return None
    if license_id in _PERMISSIVE:
        return False
    folded = license_id.casefold()
    return True if any(term in folded for term in _DERIVATIVE_TERMS) else None


class RightsPolicy(Frozen):
    require_evidence: bool = True


def validate_rights(rights: Rights, policy: RightsPolicy) -> Rights:
    missing_evidence = rights.evidence is None or not rights.evidence.strip()
    if policy.require_evidence and rights.status is not RightsStatus.UNKNOWN and missing_evidence:
        raise ConfigError(
            f"rights status {rights.status.value!r} requires evidence (rights.require_evidence)"
        )
    return rights
