import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from chaos_to_model.adapters.textfix import fix_text
from chaos_to_model.scripts import script_of

CONTEXT = 4
MIN_SPACED = 0.1
_AS_PARSED = str.maketrans(
    {"\u2044": "/", "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2022": "\u00b7"}
)
_VISIBLE = re.compile(r"(\S)")

type Context = tuple[str, str]


@dataclass(frozen=True, slots=True)
class LineEnds:
    spaced: frozenset[Context] = frozenset()
    bare: frozenset[Context] = frozenset()
    spaced_tails: frozenset[str] = frozenset()
    bare_tails: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Breaks:
    bare: tuple[int, ...]
    spaced: int


def line_ends(layer: str) -> LineEnds:
    chars, gaps = _squashed(fix_text(layer.translate(_AS_PARSED)))
    text = "".join(chars)
    spaced: set[Context] = set()
    bare: set[Context] = set()
    spaced_tails: set[str] = set()
    bare_tails: set[str] = set()
    for index in range(1, len(chars) + 1):
        last = index == len(chars)
        gap = gaps[index] + ("\n" if last else "")
        if "\n" not in gap or not _hangul(chars[index - 1]):
            continue
        before = text[max(index - CONTEXT, 0) : index]
        marked = bool(gap.split("\r")[0].split("\n")[0])
        (spaced_tails if marked else bare_tails).add(before)
        if not last and _hangul(chars[index]):
            (spaced if marked else bare).add((before, text[index : index + CONTEXT]))
    return LineEnds(
        spaced=frozenset(spaced - bare),
        bare=frozenset(bare - spaced),
        spaced_tails=frozenset(spaced_tails - bare_tails),
        bare_tails=frozenset(bare_tails - spaced_tails),
    )


def breaks(text: str, page_starts: Sequence[tuple[int, int]], ends: Mapping[int, LineEnds]) -> Breaks:
    chars, gaps = _squashed(text)
    squashed = "".join(chars)
    positions = [match.start() for match in _VISIBLE.finditer(text)]
    bare: list[int] = []
    spaced = 0
    for index in range(1, len(chars)):
        if gaps[index] != " " or not (_hangul(chars[index - 1]) and _hangul(chars[index])):
            continue
        left, right = _page_at(page_starts, positions[index - 1]), _page_at(page_starts, positions[index])
        page = ends.get(left) if left is not None else None
        if page is None:
            continue
        before = squashed[max(index - CONTEXT, 0) : index]
        if left == right:
            context = (before, squashed[index : index + CONTEXT])
            marked, unmarked = context in page.spaced, context in page.bare
        else:
            marked, unmarked = before in page.spaced_tails, before in page.bare_tails
        spaced += marked
        if unmarked:
            bare.append(positions[index] - 1)
    return Breaks(bare=tuple(bare), spaced=spaced)


def trusted(found: Iterable[Breaks]) -> bool:
    found = list(found)
    bare = sum(len(breaks.bare) for breaks in found)
    spaced = sum(breaks.spaced for breaks in found)
    return bare > 0 and spaced / (spaced + bare) >= MIN_SPACED


def _squashed(text: str) -> tuple[list[str], list[str]]:
    parts = _VISIBLE.split(text)
    return parts[1::2], parts[0::2]


def _page_at(page_starts: Sequence[tuple[int, int]], offset: int) -> int | None:
    page = None
    for number, start in page_starts:
        if start > offset:
            break
        page = number
    return page


def _hangul(char: str) -> bool:
    return script_of(char) == "Hangul"
