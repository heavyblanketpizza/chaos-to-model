from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


class PiiKind(StrEnum):
    EMAIL = "email"
    PHONE = "phone"
    IP_ADDRESS = "ip_address"
    PAYMENT_CARD = "payment_card"
    IBAN = "iban"
    KR_RRN = "kr_rrn"
    US_SSN = "us_ssn"
    PASSPORT_MRZ = "passport_mrz"


class PiiClass(StrEnum):
    CONTACT = "contact"
    FINANCIAL = "financial"
    IDENTITY = "identity"

    @property
    def rank(self) -> int:
        return _RANKS[self]


_RANKS = {PiiClass.CONTACT: 0, PiiClass.FINANCIAL: 1, PiiClass.IDENTITY: 2}

PII_CLASS: Mapping[PiiKind, PiiClass] = MappingProxyType(
    {
        PiiKind.EMAIL: PiiClass.CONTACT,
        PiiKind.PHONE: PiiClass.CONTACT,
        PiiKind.IP_ADDRESS: PiiClass.CONTACT,
        PiiKind.PAYMENT_CARD: PiiClass.FINANCIAL,
        PiiKind.IBAN: PiiClass.FINANCIAL,
        PiiKind.KR_RRN: PiiClass.IDENTITY,
        PiiKind.US_SSN: PiiClass.IDENTITY,
        PiiKind.PASSPORT_MRZ: PiiClass.IDENTITY,
    }
)


class SensitivityLevel(StrEnum):
    PUBLIC = "public"
    PERSONAL = "personal"
    PRIVATE = "private"


HEADER = "section_header"
TITLE = "title"
HEADINGS = frozenset({HEADER, TITLE})
SEPARATOR = "\n\n"
FIGURE = "figure"
CHART = "chart"


class FigureKind(StrEnum):
    CHART = "chart"
    TABLE = "table"
    DIAGRAM = "diagram"
    MAP = "map"
    PHOTOGRAPH = "photograph"
    ILLUSTRATION = "illustration"
    DECORATION = "decoration"


QUALITY_SIGNAL_SET = "c2m.heuristic/1"

AIPREF_VOCABULARY = "draft-ietf-aipref-vocab-08"


class SectionKind(StrEnum):
    BODY = "body"
    FRONT = "front"
    TOC = "toc"
    INDEX = "index"
    REFERENCES = "references"
