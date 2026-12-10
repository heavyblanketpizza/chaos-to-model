import re
import unicodedata
from collections.abc import Sequence
from datetime import date
from enum import StrEnum


class CreatorKind(StrEnum):
    PERSON = "person"
    ORGANIZATION = "organization"


class CreatorRole(StrEnum):
    AUTHOR = "author"
    EDITOR = "editor"
    TRANSLATOR = "translator"
    ILLUSTRATOR = "illustrator"
    CONTRIBUTOR = "contributor"


class MetadataField(StrEnum):
    TITLE = "title"
    CREATORS = "creators"
    PUBLISHER = "publisher"
    ISSUED = "issued"


class FieldSource(StrEnum):
    HUMAN = "human"
    MODEL = "model"
    EMBEDDED = "embedded"
    HEADING = "heading"
    DETECTED = "detected"


TITLE_MAX = 300
NAME_MAX = 200
MAX_CREATORS = 30

LINE_SPACE = frozenset("\t\n\r")
INVISIBLE = frozenset(
    "\N{ZERO WIDTH SPACE}\N{ZERO WIDTH NO-BREAK SPACE}\N{WORD JOINER}\N{MONGOLIAN VOWEL SEPARATOR}"
)
BIDI_CONTROLS = frozenset(map(chr, (*range(0x202A, 0x202F), *range(0x2066, 0x206A))))
MIN_YEAR = 1000
_INVISIBLE = dict.fromkeys(map(ord, INVISIBLE))


def clean(value: str) -> str:
    text = unicodedata.normalize("NFC", value.translate(_INVISIBLE))
    for char in text:
        if char in BIDI_CONTROLS or (char not in LINE_SPACE and unicodedata.category(char) == "Cc"):
            raise ValueError(f"control character U+{ord(char):04X} in a metadata value")
        if unicodedata.category(char) == "Cs":
            raise ValueError(f"lone surrogate U+{ord(char):04X} in a metadata value")
    collapsed = " ".join(text.split())
    if not collapsed:
        raise ValueError("a metadata value is empty")
    return collapsed


def placeholder_key(value: str) -> str:
    return clean(value).casefold()


PLACEHOLDER_TITLES = frozenset(
    placeholder_key(title)
    for title in (
        "untitled",
        "untitled document",
        "제목 없음",
        "제목없음",
        "무제",
        "새 문서",
        "문서1",
        "document",
        "doc1",
        "noname",
        "title",
        "temp",
    )
)
PLACEHOLDER_NAMES = frozenset(
    placeholder_key(name)
    for name in (
        "administrator",
        "admin",
        "user",
        "owner",
        "author",
        "unknown",
        "anonymous",
        "사용자",
        "작성자",
        "관리자",
        "한컴",
        "hancom",
        "hwp",
        "microsoft",
        "microsoft office user",
        "windows user",
        "pc",
        "hp",
        "dell",
        "lenovo",
        "samsung",
    )
)
TITLE_EXTENSIONS = (
    ".hwp",
    ".hwpx",
    ".pdf",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".txt",
    ".rtf",
)
TITLE_PREFIXES = ("microsoft word - ", "microsoft powerpoint - ", "microsoft excel - ")

_DIGITS = re.compile(r"[0-9]+")


def _has_prefix(key: str) -> bool:
    return f"{key} ".startswith(TITLE_PREFIXES)


def is_placeholder_title(value: str) -> bool:
    try:
        key = placeholder_key(value)
    except ValueError:
        return True
    return key in PLACEHOLDER_TITLES or key.endswith(TITLE_EXTENSIONS) or _has_prefix(key)


def is_placeholder_name(value: str) -> bool:
    try:
        key = placeholder_key(value)
    except ValueError:
        return True
    return key in PLACEHOLDER_NAMES or _DIGITS.fullmatch(key) is not None


def title_problem(value: str) -> str | None:
    try:
        text = clean(value)
    except ValueError as error:
        return str(error)
    if len(text) > TITLE_MAX:
        return f"the title is longer than {TITLE_MAX} characters"
    folded = text.casefold()
    if folded.endswith(TITLE_EXTENSIONS):
        return "the title ends in a file extension; leave it out"
    if _has_prefix(folded):
        return "the title starts with an application prefix such as 'Microsoft Word - '; leave it out"
    return None


def name_problem(value: str) -> str | None:
    try:
        text = clean(value)
    except ValueError as error:
        return str(error)
    if len(text) > NAME_MAX:
        return f"the name is longer than {NAME_MAX} characters"
    return None


_ISSUED = re.compile(r"(?P<year>[0-9]{4})(?:-(?P<month>[0-9]{2})(?:-(?P<day>[0-9]{2}))?)?(?![0-9])")


def parse_issued(value: str, *, today: date) -> str | None:
    found = _ISSUED.fullmatch(value)
    if found is None:
        return None
    year, month, day = (1 if part is None else int(part) for part in found.group("year", "month", "day"))
    if not MIN_YEAR <= year <= today.year + 1:
        return None
    try:
        date(year, month, day)
    except ValueError:
        return None
    return value


def embedded_issued(value: str | None, *, today: date) -> str | None:
    found = None if value is None else _ISSUED.match(value)
    return None if found is None else parse_issued(found[0], today=today)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


_COLOPHON_WORDING = {
    "ko": (
        "발행",
        "펴낸곳",
        "펴낸이",
        "지은이",
        "옮긴이",
        "엮은이",
        "저자",
        "역자",
        "출판",
        "출판등록",
        "등록번호",
        "인쇄",
        "초판",
        "판권",
        "저작권",
        "정가",
        "ISBN",
        "CIP",
    ),
    "en": (
        "isbn",
        "copyright",
        "©",
        "all rights reserved",
        "published by",
        "first published",
        "printed in",
        "library of congress",
        "edition",
    ),
    "ja": ("発行", "発行所", "発行者", "著者", "印刷", "初版", "定価"),
    "zh": ("出版", "出版社", "作者", "版权", "印刷", "版次", "定价"),
}
_FOLDED_WORDING = tuple(
    dict.fromkeys(" ".join(_fold(word).split()) for words in _COLOPHON_WORDING.values() for word in words)
)
_CONSUMED = "\0"
_LATIN_LETTER = re.compile("[a-z]")


def _marker_pattern(word: str) -> re.Pattern[str]:
    if _LATIN_LETTER.search(word) is None:
        return re.compile(r"\s*".join(map(re.escape, word)))
    return re.compile(rf"(?<![a-z]){r'\s*'.join(map(re.escape, word.split(' ')))}(?![a-z])")


_MARKER_PATTERNS = tuple(
    _marker_pattern(word) for word in sorted(_FOLDED_WORDING, key=lambda word: -len("".join(word.split())))
)


def _colophon_score(page: str) -> int:
    text = _fold(page)
    score = 0
    for pattern in _MARKER_PATTERNS:
        text, hits = pattern.subn(_CONSUMED, text)
        score += hits > 0
    return score


def colophon_pages(pages: Sequence[str], *, threshold: int = 3, limit: int = 3) -> tuple[int, ...]:
    scored = [(_colophon_score(page), number) for number, page in enumerate(pages, start=1)]
    best = sorted(
        (entry for entry in scored if entry[0] >= threshold), key=lambda entry: (-entry[0], entry[1])
    )
    return tuple(number for _, number in best[:limit])
