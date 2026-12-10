import pytest

from chaos_to_model.config import PiiConfig
from chaos_to_model.core.curation import PiiKind, SensitivityLevel
from chaos_to_model.stages.pii import detect, sensitivity_verdict


@pytest.mark.parametrize(
    ("text", "regions", "expected"),
    [
        (
            "Mail ada@example.org or call 010-1234-5678.",
            ("US", "KR"),
            [(PiiKind.EMAIL, "ada@example.org"), (PiiKind.PHONE, "010-1234-5678")],
        ),
        ("0-306-40615-2", ("US", "KR"), []),
        ("ISBN 0-306-40615-2 02-123-4567", ("US", "KR"), [(PiiKind.PHONE, "02-123-4567")]),
        ("ISBN\n02-123-4567", ("US", "KR"), [(PiiKind.PHONE, "02-123-4567")]),
        ("card 4111 1111 1111 1111 now", ("US", "KR"), [(PiiKind.PAYMENT_CARD, "4111 1111 1111 1111")]),
        ("call +1 650 253 0000 today", ("US", "KR"), [(PiiKind.PHONE, "+1 650 253 0000")]),
        ("IBAN DE89 3704 0044 0532 0130 00", ("DE",), [(PiiKind.IBAN, "DE89 3704 0044 0532 0130 00")]),
    ],
)
def test_detect(text: str, regions: tuple[str, ...], expected: list[tuple[PiiKind, str]]) -> None:
    assert [(span.kind, text[span.start : span.end]) for span in detect(text, regions)] == expected


@pytest.mark.parametrize(
    ("counts", "chars", "level", "reason"),
    [
        ({PiiKind.KR_RRN: 1}, 50_000, SensitivityLevel.PRIVATE, "kr_rrn"),
        ({PiiKind.PAYMENT_CARD: 1, PiiKind.EMAIL: 3}, 50_000, SensitivityLevel.PRIVATE, "payment_card"),
        ({PiiKind.EMAIL: 2}, 1_000, SensitivityLevel.PERSONAL, "2 contact findings per 1,000 characters"),
        ({PiiKind.EMAIL: 2}, 100_000, SensitivityLevel.PUBLIC, "0.02 contact findings per 1,000 characters"),
        ({}, 0, SensitivityLevel.PUBLIC, "no personal data found"),
    ],
)
def test_verdict(counts: dict[PiiKind, int], chars: int, level: SensitivityLevel, reason: str) -> None:
    verdict, why, _ = sensitivity_verdict(counts, chars, PiiConfig())
    assert verdict is level
    assert reason in why


def test_density_is_reported() -> None:
    assert sensitivity_verdict({PiiKind.PHONE: 1}, 4_000, PiiConfig())[2] == 0.25
