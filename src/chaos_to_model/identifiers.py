import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from itertools import cycle

from chaos_to_model.core.curation import PiiKind


@dataclass(frozen=True, slots=True)
class Span:
    kind: PiiKind
    start: int
    end: int
    detector: str


def find_identifiers(text: str) -> list[Span]:
    detectors = (_emails, _ipv4, _cards, _ibans, _rrns, _ssns, _mrz)
    spans = [span for detect in detectors for span in detect(text)]
    return sorted(spans, key=lambda span: (span.start, span.end, span.kind))


_EMAIL = re.compile(
    r"(?<![A-Za-z0-9_.%+-])[A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}(?![A-Za-z0-9-])"
)
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4 = re.compile(rf"(?<![\d.]){_OCTET}(?:\.{_OCTET}){{3}}(?!\d|\.\d)")
_SINGLE_DIGIT_QUAD = 7


def _emails(text: str) -> Iterator[Span]:
    for match in _EMAIL.finditer(text):
        yield Span(PiiKind.EMAIL, match.start(), match.end(), "regex")


def _ipv4(text: str) -> Iterator[Span]:
    for match in _IPV4.finditer(text):
        if len(match.group()) > _SINGLE_DIGIT_QUAD:
            yield Span(PiiKind.IP_ADDRESS, match.start(), match.end(), "regex")


_CARD = re.compile(
    r"(?<![\d-])(?:"
    r"\d{4}([ -])\d{4}\1\d{4}\1\d{1,4}(?:\1\d{1,3})?"
    r"|\d{4}([ -])\d{6}\2\d{4,5}"
    r"|\d{13,19}"
    r")(?![\d-])"
)
_ISSUERS: tuple[tuple[str, str, range], ...] = (
    ("4", "4", range(16, 20, 3)),
    ("51", "55", range(16, 17)),
    ("2221", "2720", range(16, 17)),
    ("34", "34", range(15, 16)),
    ("37", "37", range(15, 16)),
    ("6011", "6011", range(16, 20)),
    ("644", "649", range(16, 20)),
    ("65", "65", range(16, 20)),
    ("3528", "3589", range(16, 20)),
    ("62", "62", range(16, 20)),
    ("300", "305", range(14, 20)),
    ("36", "36", range(14, 20)),
    ("38", "38", range(14, 20)),
)


def luhn_valid(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2:
            value = value * 2 - 9 if value > 4 else value * 2  # noqa: PLR2004
        total += value
    return total % 10 == 0


def _issued(digits: str) -> bool:
    return any(
        low <= digits[: len(low)] <= high and len(digits) in lengths for low, high, lengths in _ISSUERS
    )


def _cards(text: str) -> Iterator[Span]:
    for match in _CARD.finditer(text):
        digits = re.sub(r"[ -]", "", match.group())
        if _issued(digits) and luhn_valid(digits):
            yield Span(PiiKind.PAYMENT_CARD, match.start(), match.end(), "luhn")


# fmt: off
_IBAN_LENGTHS = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16, "BG": 22, "BH": 22, "BI": 27,
    "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28, "CZ": 24, "DE": 22, "DJ": 27, "DK": 18, "DO": 28,
    "EE": 20, "EG": 29, "ES": 24, "FI": 18, "FK": 18, "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23,
    "GL": 18, "GR": 27, "GT": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27,
    "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "LY": 25,
    "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MN": 20, "MR": 27, "MT": 31, "MU": 30, "NI": 28, "NL": 18,
    "NO": 15, "OM": 23, "PK": 24, "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "RU": 33,
    "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "SO": 23, "ST": 25, "SV": 28,
    "TL": 23, "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20, "YE": 30,
}
# fmt: on
_IBAN_START = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}")


def iban_valid(compact: str) -> bool:
    if _IBAN_LENGTHS.get(compact[:2]) != len(compact) or not compact.isascii() or not compact.isalnum():
        return False
    rearranged = compact[4:] + compact[:4]
    return int("".join(str(int(char, 36)) for char in rearranged)) % 97 == 1


def _ibans(text: str) -> Iterator[Span]:
    for match in _IBAN_START.finditer(text):
        length = _IBAN_LENGTHS.get(match.group()[:2])
        if length is None:
            continue
        compact: list[str] = []
        position = end = match.start()
        while position < len(text) and len(compact) < length:
            char = text[position]
            if char.isascii() and (char.isdigit() or char.isupper()):
                compact.append(char)
                end = position + 1
            elif char != " " or text[position + 1 : position + 2] in {"", " "}:
                break
            position += 1
        if end < len(text) and text[end].isascii() and text[end].isalnum():
            continue
        if iban_valid("".join(compact)):
            yield Span(PiiKind.IBAN, match.start(), end, "mod97")


_RRN = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})-([1-8])\d{6}(?!\d)")
_RRN_CENTURY = {"1": 1900, "2": 1900, "5": 1900, "6": 1900, "3": 2000, "4": 2000, "7": 2000, "8": 2000}
_SSN = re.compile(r"(?<![\d-])(\d{3})-(\d{2})-(\d{4})(?![\d-])")


def _real_date(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def _rrns(text: str) -> Iterator[Span]:
    for match in _RRN.finditer(text):
        year, month, day, gender = match.groups()
        born = _RRN_CENTURY[gender] + int(year), int(month), int(day)
        if not _real_date(*born):
            continue
        if gender in "1234" and born < _RRN_UNCHECKED and not _rrn_checks(match.group().replace("-", "")):
            continue
        yield Span(PiiKind.KR_RRN, match.start(), match.end(), "date")


_RRN_UNCHECKED = (2020, 10, 1)


def _rrn_checks(digits: str) -> bool:
    total = sum(int(digit) * weight for digit, weight in zip(digits[:12], cycle(range(2, 10)), strict=False))
    return (11 - total % 11) % 10 == int(digits[12])


def _ssns(text: str) -> Iterator[Span]:
    for match in _SSN.finditer(text):
        area, group, serial = match.groups()
        if area not in {"000", "666"} and not area.startswith("9") and group != "00" and serial != "0000":
            yield Span(PiiKind.US_SSN, match.start(), match.end(), "ssa-rules")


_MRZ_LINE = re.compile(r"(?<![A-Z0-9<])[A-Z0-9<]{30,44}(?![A-Z0-9<])")


def _mrz_value(char: str) -> int:
    return 0 if char == "<" else int(char, 36)


def _check_digit(field: str) -> int:
    return sum(_mrz_value(char) * weight for char, weight in zip(field, cycle((7, 3, 1)), strict=False)) % 10


def _verifies(field: str, check: str) -> bool:
    if check == "<":
        return set(field) <= {"<"}
    return check.isdigit() and int(check) == _check_digit(field)


def _date_field(field: str) -> bool:
    return field.isdigit() and 1 <= int(field[2:4]) <= 12 and 1 <= int(field[4:6]) <= 31  # noqa: PLR2004


def mrz_line_valid(line: str) -> bool:
    if len(line) in {36, 44}:
        return (
            _verifies(line[0:9], line[9])
            and _date_field(line[13:19])
            and _verifies(line[13:19], line[19])
            and _date_field(line[21:27])
            and _verifies(line[21:27], line[27])
            and (len(line) == 36 or _verifies(line[28:42], line[42]))  # noqa: PLR2004
            and _verifies(line[0:10] + line[13:20] + line[21:-1], line[-1])
        )
    if len(line) == 30:  # noqa: PLR2004
        return (
            _date_field(line[0:6])
            and _verifies(line[0:6], line[6])
            and line[7] in "MFX<"
            and _date_field(line[8:14])
            and _verifies(line[8:14], line[14])
        )
    return False


def _mrz(text: str) -> Iterator[Span]:
    for match in _MRZ_LINE.finditer(text):
        line = match.group()
        if not mrz_line_valid(line):
            continue
        above = re.search(rf"(?<![A-Z0-9<])[A-Z0-9<]{{{len(line)}}}\Z", text[: match.start()].rstrip())
        start = match.start() if above is None else above.start()
        yield Span(PiiKind.PASSPORT_MRZ, start, match.end(), "icao-9303")


_HYPHENS = "-\u2010\u2011"
_ISBN_LABEL = re.compile(rf"\bISBN(?:[{_HYPHENS}]?1[03])?\s*[:\uff1a]?\s*(?:\|\s*)?", re.IGNORECASE)
_EAN_BOOKLAND = frozenset({"978", "979"})


def isbn13(candidate: str) -> str | None:
    compact = re.sub(r"[\s-]", "", candidate).upper()
    if len(compact) == 13 and compact.isdigit() and compact.startswith(("978", "979")):  # noqa: PLR2004
        return compact if compact[-1] == _isbn13_check(compact[:12]) else None
    if len(compact) == 10 and compact[:9].isdigit() and (compact[9].isdigit() or compact[9] == "X"):  # noqa: PLR2004
        values = [int(char) for char in compact[:9]] + [10 if compact[9] == "X" else int(compact[9])]
        if sum(weight * value for weight, value in zip(range(10, 0, -1), values, strict=True)) % 11:
            return None
        body = "978" + compact[:9]
        return body + _isbn13_check(body)
    return None


def _isbn13_check(body: str) -> str:
    total = sum(int(char) * (3 if position % 2 else 1) for position, char in enumerate(body))
    return str((10 - total % 10) % 10)


def find_isbns(text: str) -> list[str]:
    return sorted({code for _, _, code in _isbns(text)})


def _isbns(text: str) -> Iterator[tuple[int, int, str]]:
    for label in _ISBN_LABEL.finditer(text):
        digits, end = _isbn_digits(text, label.end())
        if (code := isbn13(digits)) is not None:
            yield label.start(), end, code


def _isbn_digits(text: str, position: int) -> tuple[str, int]:
    digits: list[str] = []
    while position < len(text) and len(digits) < (13 if "".join(digits[:3]) in _EAN_BOOKLAND else 10):
        char = text[position]
        if char.isdigit() and char.isascii():
            digits.append(char)
        elif char in "Xx" and len(digits) == 9:  # noqa: PLR2004
            digits.append("X")
            position += 1
            break
        elif not (
            (char == " " or char in _HYPHENS)
            and digits
            and (following := text[position + 1 : position + 2])
            and (following.isdigit() or (following in "Xx" and len(digits) == 9))  # noqa: PLR2004
        ):
            break
        position += 1
    return "".join(digits), position


_LCCN = re.compile(r"[a-z]{0,3}(?:[0-9]{8}|[0-9]{10})")
_LCCN_LABEL = re.compile(
    r"\b(?:LCCN|Library of Congress (?:Control|Catalog(?:ue)? Card) (?:Number|No\.?))\s*:?\s*", re.IGNORECASE
)
_LCCN_VALUE = re.compile(r"[A-Za-z]{0,3} ?[0-9]{2}(?:[0-9]{2})?-?[0-9]{1,6}")
_OCLC = re.compile(
    r"(?:\bOCLC\b\s*(?:#|no\.?|number)?\s*:?\s*|\(OCoLC\)\s*)(?:ocm|ocn|on)?([0-9]{1,12})\b", re.IGNORECASE
)
_OCLC_URN = re.compile(r"(?:urn:oclc:(?:record:)?|\(OCoLC\))(?:ocm|ocn|on)?([0-9]{1,12})", re.IGNORECASE)
_LCCN_URN = re.compile(r"(?:urn:lccn:|info:lccn/)(.+)", re.IGNORECASE)
_ISBN_URN = re.compile(r"(?:urn:)?isbn:?\s*", re.IGNORECASE)


def normalize_lccn(text: str) -> str | None:
    compact = re.sub(r"\s", "", text).split("/", 1)[0].lower()
    if "-" in compact:
        year, _, serial = compact.partition("-")
        if not serial.isascii() or not serial.isdigit() or len(serial) > 6:  # noqa: PLR2004
            return None
        compact = year + serial.zfill(6)
    return compact if _LCCN.fullmatch(compact) else None


def find_lccns(text: str) -> list[str]:
    return sorted({lccn for _, _, lccn in _lccns(text)})


def _lccns(text: str) -> Iterator[tuple[int, int, str]]:
    for label in _LCCN_LABEL.finditer(text):
        value = _LCCN_VALUE.match(text, label.end())
        if value is not None and (lccn := normalize_lccn(value[0])) is not None:
            yield label.start(), value.end(), lccn


def catalog_spans(text: str) -> list[tuple[int, int]]:
    spans = [(start, end) for start, end, _ in (*_isbns(text), *_lccns(text))]
    return spans + [(match.start(), match.end()) for match in _OCLC.finditer(text)]


def _oclc_number(digits: str) -> str | None:
    return digits.lstrip("0") or None


def find_oclc_numbers(text: str) -> list[str]:
    return sorted({number for match in _OCLC.finditer(text) if (number := _oclc_number(match[1]))}, key=int)


def typed_identifier(identifier: str) -> tuple[str, str] | None:
    value = identifier.strip()
    if oclc := _OCLC_URN.fullmatch(value):
        return ("oclc", number) if (number := _oclc_number(oclc[1])) else None
    if lccn := _LCCN_URN.fullmatch(value):
        return ("lccn", normalized) if (normalized := normalize_lccn(lccn[1])) else None
    isbn = (
        isbn13(_ISBN_URN.sub("", value, count=1)) if _ISBN_URN.match(value) or value[:1].isdigit() else None
    )
    return ("isbn", isbn) if isbn else None
