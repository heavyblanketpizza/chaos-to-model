import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from typing import NamedTuple

_MARKDOWN_SYNTAX = str.maketrans("", "", "#*_|`>")
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold().translate(_MARKDOWN_SYNTAX)
    return _WHITESPACE.sub(" ", folded).strip()


def trigrams(text: str) -> Counter[str]:
    if len(text) < 3:  # noqa: PLR2004
        return Counter([text] if text else [])
    return Counter(text[i : i + 3] for i in range(len(text) - 2))


def trigram_f1(a: str, b: str) -> float:
    grams_a, grams_b = trigrams(normalize(a)), trigrams(normalize(b))
    total = grams_a.total() + grams_b.total()
    if total == 0:
        return 1.0
    return 2 * (grams_a & grams_b).total() / total


class MatchKey(NamedTuple):
    key: str
    offsets: tuple[int, ...]


def match_key(text: str) -> MatchKey:
    key: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(text):
        for part in unicodedata.normalize("NFKD", char).casefold():
            if unicodedata.category(part)[0] in "LMN":
                key.append(part)
                offsets.append(index)
    return MatchKey("".join(key), tuple(offsets))


def occurrences(passage: MatchKey, quote: str) -> Iterator[tuple[int, int]]:
    wanted = match_key(quote).key
    offsets = passage.offsets
    found = passage.key.find(wanted) if wanted else -1
    while found >= 0:
        end = found + len(wanted)
        starts_whole = found == 0 or offsets[found - 1] != offsets[found]
        ends_whole = end == len(offsets) or offsets[end] != offsets[end - 1]
        if starts_whole and ends_whole:
            yield offsets[found], offsets[end - 1] + 1
        found = passage.key.find(wanted, found + 1)


def locate(passage: MatchKey, quote: str) -> tuple[int, int] | None:
    return next(occurrences(passage, quote), None)


def copied_share(output: str, passage: str, *, width: int = 32) -> float:
    copied, source = match_key(output).key, match_key(passage).key
    if not copied:
        return 0.0
    if len(copied) < width:
        return 1.0 if copied in source else 0.0
    windows = {source[i : i + width] for i in range(len(source) - width + 1)}
    total = len(copied) - width + 1
    return sum(copied[i : i + width] in windows for i in range(total)) / total


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SEPARATORS = str.maketrans("", "", ".,")


def numbers(text: str) -> frozenset[str]:
    found = (
        match.group().translate(_SEPARATORS)
        for match in _NUMBER.finditer(unicodedata.normalize("NFKC", text))
    )
    return frozenset(number for number in found if len(number) >= 2)  # noqa: PLR2004
