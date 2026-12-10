import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.core.curation import PiiKind
from chaos_to_model.identifiers import (
    find_identifiers,
    find_isbns,
    find_lccns,
    find_oclc_numbers,
    iban_valid,
    isbn13,
    luhn_valid,
    mrz_line_valid,
    normalize_lccn,
    typed_identifier,
)

TD3_LINE_1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
TD3_LINE_2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"


def kinds(text: str) -> list[tuple[PiiKind, str]]:
    return [(span.kind, text[span.start : span.end]) for span in find_identifiers(text)]


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("write to a.b+c@mail.example.co.kr today", PiiKind.EMAIL, "a.b+c@mail.example.co.kr"),
        ("server 192.168.0.1 answered", PiiKind.IP_ADDRESS, "192.168.0.1"),
        ("card 4111 1111 1111 1111 expires", PiiKind.PAYMENT_CARD, "4111 1111 1111 1111"),
        ("card 5500-0000-0000-0004.", PiiKind.PAYMENT_CARD, "5500-0000-0000-0004"),
        ("amex 378282246310005 ok", PiiKind.PAYMENT_CARD, "378282246310005"),
        ("amex 3782 822463 10005 ok", PiiKind.PAYMENT_CARD, "3782 822463 10005"),
        ("IBAN GB82 WEST 1234 5698 7654 32 AND MORE", PiiKind.IBAN, "GB82 WEST 1234 5698 7654 32"),
        ("pay DE89370400440532013000 now", PiiKind.IBAN, "DE89370400440532013000"),
        ("계좌 DE89370400440532013000으로", PiiKind.IBAN, "DE89370400440532013000"),
        ("문의는 gahram@example.com으로", PiiKind.EMAIL, "gahram@example.com"),
        ("请发送至gahram@example.com。", PiiKind.EMAIL, "gahram@example.com"),
        ("주민등록번호 900101-1234568 입니다", PiiKind.KR_RRN, "900101-1234568"),
        ("born 2004: 040229-3234562", PiiKind.KR_RRN, "040229-3234562"),
        ("SSN 078-05-1120.", PiiKind.US_SSN, "078-05-1120"),
        (f"{TD3_LINE_2}", PiiKind.PASSPORT_MRZ, TD3_LINE_2),
    ],
)
def test_detects(text: str, kind: PiiKind, value: str) -> None:
    assert kinds(text) == [(kind, value)]


def test_mrz_span_includes_the_name_line() -> None:
    text = f"Passport\n{TD3_LINE_1}\n{TD3_LINE_2}\n"
    assert kinds(text) == [(PiiKind.PASSPORT_MRZ, f"{TD3_LINE_1}\n{TD3_LINE_2}")]


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1112",
        "1234 5678 9012 3456",
        "4111 1111 1111 111",
        "GB82 WEST 1234 5698 7654 33",
        "GB82 WEST 1234 5698 7654",
        "901301-1234567",
        "900230-1234567",
        "110111-1234567",
        "901231-9234567",
        "9001011234567",
        "000-12-3456",
        "666-12-3456",
        "912-12-3456",
        "123-00-4567",
        "123-45-0000",
        "1.2.3.4.5",
        "§ 4.2.1.3",
        "JAN 4901234567894",
        "999.1.1.1",
        "version 2.135.0 released",
        "user@localhost",
        "page 12 of 300, in 1998",
        TD3_LINE_2[:9] + "7" + TD3_LINE_2[10:],
        "ISBN 978-3-16-148410-0",
    ],
)
def test_rejects(text: str) -> None:
    assert find_identifiers(text) == []


@pytest.mark.parametrize(
    ("digits", "valid"),
    [("4111111111111111", True), ("4111111111111112", False), ("79927398713", True), ("0", True)],
)
def test_luhn(digits: str, *, valid: bool) -> None:
    assert luhn_valid(digits) is valid


def test_iban_and_mrz_validators() -> None:
    assert iban_valid("GB82WEST12345698765432")
    assert not iban_valid("GB82WEST12345698765433")
    assert not iban_valid("ZZ82WEST12345698765432")
    assert mrz_line_valid(TD3_LINE_2)
    assert not mrz_line_valid(TD3_LINE_1)
    assert not mrz_line_valid("D231458907UTO7408121F1204159<<<<<<<6"), "a wrong date check digit"
    assert not mrz_line_valid("7408122F1204158UTO<<<<<<<<<<<6")


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ("978-3-16-148410-0", "9783161484100"),
        ("0-306-40615-2", "9780306406157"),
        ("080442957X", "9780804429573"),
        ("978-3-16-148410-1", None),
        ("0-306-40615-3", None),
        ("123", None),
    ],
)
def test_isbn13(candidate: str, expected: str | None) -> None:
    assert isbn13(candidate) == expected


def test_find_isbns() -> None:
    text = (
        "ISBN 978-3-16-148410-0 (hardcover)\nISBN-10: 0-306-40615-2 and 1234\n"
        "isbn 978 3 16 148410 0\nISBN 978-3-16-148410-1\nprinted 978-0-306-40615-7"
    )
    assert find_isbns(text) == ["9780306406157", "9783161484100"]


def test_find_isbns_reads_a_full_width_colon_and_typeset_hyphens() -> None:
    assert find_isbns("ISBN\uff1a978\u20103\u201016\u2011148410\u20110") == ["9783161484100"]
    assert find_isbns("ISBN 0-8044-2957-X 02-123-4567") == ["9780804429573"]


def _luhn_complete(body: str) -> str:
    for check in "0123456789":
        if luhn_valid(body + check):
            return body + check
    raise AssertionError("unreachable: some check digit always satisfies Luhn")


@given(st.text(alphabet="0123456789", min_size=14, max_size=14))
def test_generated_luhn_cards_are_found(body: str) -> None:
    number = _luhn_complete("4" + body)
    grouped = " ".join(number[i : i + 4] for i in range(0, 16, 4))
    assert kinds(f"pay with {grouped} please") == [(PiiKind.PAYMENT_CARD, grouped)]


@given(st.text(max_size=300))
def test_spans_are_within_text_and_ordered(text: str) -> None:
    spans = find_identifiers(text)
    assert all(0 <= span.start < span.end <= len(text) for span in spans)
    assert spans == sorted(spans, key=lambda span: (span.start, span.end))


@pytest.mark.parametrize("line", ["D231458907UTO7408122F1204159<<<<<<<6", "7408122F1204159UTO<<<<<<<<<<<6"])
def test_td2_and_td1_data_lines_are_found(line: str) -> None:
    assert mrz_line_valid(line)
    assert kinds(f"card back:\n{line}\n") == [(PiiKind.PASSPORT_MRZ, line)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("n78-890351", "n78890351"),
        ("n78-89035", "n78089035"),
        ("n 78890351 ", "n78890351"),
        (" 85000002 ", "85000002"),
        ("85-2 ", "85000002"),
        ("2001-000002", "2001000002"),
        ("75-425165//r75", "75425165"),
        (" 79139101 /AC/r932", "79139101"),
        ("78-8903515", None),
        ("n7889035", None),
        ("abcd12345678", None),
    ],
)
def test_normalize_lccn(text: str, expected: str | None) -> None:
    assert normalize_lccn(text) == expected


def test_find_lccns() -> None:
    assert find_lccns("Library of Congress Control Number: 2001-000002") == ["2001000002"]
    assert find_lccns("LCCN 85-2. Printed in the USA.") == ["85000002"]
    assert find_lccns("Library of Congress Catalog Card Number 75-425165") == ["75425165"]
    assert find_lccns("Pages 85-2 and 2001-000002, unintroduced.") == []


def test_find_oclc_numbers() -> None:
    assert find_oclc_numbers("OCLC 12345678") == ["12345678"]
    assert find_oclc_numbers("Catalogued as (OCoLC)ocm00012345.") == ["12345"]
    assert find_oclc_numbers("OCLC no. ocn123456789; OCLC #123") == ["123", "123456789"]
    assert find_oclc_numbers("12345678 and OCLC 0") == []


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("urn:isbn:978-3-16-148410-0", ("isbn", "9783161484100")),
        ("ISBN 0-306-40615-2", ("isbn", "9780306406157")),
        ("9780306406157", ("isbn", "9780306406157")),
        ("urn:oclc:12345", ("oclc", "12345")),
        ("urn:oclc:record:000012345", ("oclc", "12345")),
        ("(OCoLC)ocm00012345", ("oclc", "12345")),
        ("urn:lccn:2001000002", ("lccn", "2001000002")),
        ("info:lccn/n78-890351", ("lccn", "n78890351")),
        ("urn:uuid:0e3b1e4c-7a6f-4c2b-9d61-2f0b8f4d0c11", None),
        ("doi:10.1000/182", None),
        ("urn:isbn:9783161484101", None),
    ],
)
def test_typed_identifier(identifier: str, expected: tuple[str, str] | None) -> None:
    assert typed_identifier(identifier) == expected
