import ast
import math
import re
import unicodedata
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import pairwise

from chaos_to_model.config import LanguageConfig
from chaos_to_model.core.multimodal import NormBBox, VisualEvidence
from chaos_to_model.core.synthesis import REFUSAL
from chaos_to_model.scripts import dominant_script
from chaos_to_model.stages.language import UNDETERMINED, language_of
from chaos_to_model.stages.pii import detect
from chaos_to_model.store.rows import Check, Evidence
from chaos_to_model.text import MatchKey, copied_share, locate, match_key, numbers

_WIDTH = 32
_DENSE_WIDTH = 12
_DENSE_SCRIPTS = frozenset({"Han", "Hiragana", "Katakana"})
MIN_QUOTE = 20
MAX_QUOTES = 3
_DETAIL = 80

_PREAMBLE = re.compile(
    r"(?:(?:here(?:'s|\s+is|\s+are)|sure|certainly|of course|below (?:is|are)|rewritten|다음은|아래는)\b"
    r"|以下是|以下は|好的|当然)",
    re.IGNORECASE,
)
_THINK_TAG = re.compile(r"</?think>")


@dataclass(frozen=True, slots=True)
class Verifier:
    language: LanguageConfig
    regions: tuple[str, ...]


def finished(finish_reason: str | None) -> Check:
    return Check(name="finished", passed=finish_reason == "stop", detail=finish_reason)


def parsed(error: str | None) -> Check:
    return Check(name="parsed", passed=error is None, detail=None if error is None else error[:_DETAIL])


def language(text: str, expected: str, config: LanguageConfig) -> tuple[Check, str, float]:
    detected, score, _ = language_of(text, config)
    passed = UNDETERMINED in {expected, detected} or detected == expected
    return Check(name="language", passed=passed, detail=detected), detected, score


def length(text: str, minimum: int) -> Check:
    return Check(name="length", passed=len(text) >= minimum, detail=str(len(text)))


def preamble(text: str) -> Check:
    if (leaked := _THINK_TAG.search(text)) is not None:
        return Check(name="preamble", passed=False, detail=leaked.group())
    first = text.lstrip().split("\n", 1)[0]
    found = _PREAMBLE.match(first)
    return Check(name="preamble", passed=found is None, detail=None if found is None else found.group())


def invented_numbers(text: str, passage: str) -> Check:
    invented = sorted(numbers(text) - numbers(passage))
    return Check(name="numbers", passed=not invented, detail=", ".join(invented) or None)


def copy(text: str, passage: str, max_copy: float) -> Check:
    width = _DENSE_WIDTH if dominant_script(passage) in _DENSE_SCRIPTS else _WIDTH
    share = copied_share(text, passage, width=width)
    return Check(name="copy", passed=share <= max_copy, detail=f"{share:.3f}")


def personal_data(text: str, passage: MatchKey, regions: Sequence[str]) -> Check:
    invented = sorted(
        {
            span.kind.value
            for span in detect(text, regions)
            if match_key(text[span.start : span.end]).key not in passage.key
        }
    )
    return Check(name="personal_data", passed=not invented, detail=", ".join(invented) or None)


def evidence(quotes: Sequence[str], passage: MatchKey) -> tuple[Check, tuple[Evidence, ...]]:
    if not 1 <= len(quotes) <= MAX_QUOTES:
        detail = f"{len(quotes)} quotes; 1 to 3 quotes are needed"
        return Check(name="evidence", passed=False, detail=detail), ()
    found: list[Evidence] = []
    for quote in quotes:
        if len(match_key(quote).key) < MIN_QUOTE:
            return Check(
                name="evidence", passed=False, detail=f"shorter than {MIN_QUOTE}: {quote[:_DETAIL]}"
            ), ()
        span = locate(passage, quote)
        if span is None:
            return Check(name="evidence", passed=False, detail=f"not in the passage: {quote[:_DETAIL]}"), ()
        found.append(Evidence(quote=quote, start=span[0], end=span[1]))
    return Check(name="evidence", passed=True, detail=None), tuple(found)


def short_answer(answer: str | None, passage: str, quotes: Sequence[Evidence]) -> Check:
    if answer is None:
        return Check(name="short_answer", passed=True, detail=None)
    inside = any(locate(match_key(passage[quote.start : quote.end]), answer) is not None for quote in quotes)
    return Check(name="short_answer", passed=inside, detail=None if inside else answer[:_DETAIL])


def refusal(answer: str) -> Check:
    found = REFUSAL.search(answer)
    return Check(name="refusal", passed=found is None, detail=None if found is None else found.group())


_GUILLEMETS = re.compile(r"«([^«»]+)»")


def rationale_quotes(rationale: str | None, passage: MatchKey) -> Check:
    quotes = [] if rationale is None else _GUILLEMETS.findall(rationale)
    if not quotes:
        return Check(name="rationale_quotes", passed=False, detail="no «…» quote")
    missing = next((quote for quote in quotes if locate(passage, quote) is None), None)
    if missing is not None:
        return Check(name="rationale_quotes", passed=False, detail=f"not in the passage: {missing[:_DETAIL]}")
    return Check(name="rationale_quotes", passed=True, detail=None)


def qa_appended(text: str) -> Check:
    lines = text.rstrip().split("\n")
    passed = len(lines) >= 3 and all(line.strip() for line in lines[-2:])  # noqa: PLR2004
    return Check(name="qa_appended", passed=passed, detail=None)


_COLONS = ":\uff1a"
_SPEAKER = re.compile(
    rf"^\s*[*_]{{0,2}}([^\s{_COLONS}*_][^{_COLONS}\n]{{0,39}}?)[*_]{{0,2}}\s*[{_COLONS}][*_]{{0,2}}\s*\S",
    re.MULTILINE,
)


def _speakers(text: str) -> list[str]:
    return [match_key(label).key for label in _SPEAKER.findall(text)]


def turns(text: str, minimum: int) -> Check:
    found = len(_speakers(text))
    return Check(name="turns", passed=found >= minimum, detail=str(found))


def two_speakers(text: str) -> Check:
    speakers = _speakers(text)
    named = sorted(set(speakers))
    alternate = all(first != second for first, second in pairwise(speakers))
    passed = len(named) == 2 and alternate  # noqa: PLR2004
    return Check(name="two_speakers", passed=passed, detail=None if passed else ", ".join(named)[:_DETAIL])


_VALUE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _results(a: float, b: float) -> tuple[float, ...]:
    return (a + b, a - b, a * b, *((a / b,) if b else ()))


def _values(text: str) -> dict[str, float]:
    surfaces = (match.group() for match in _VALUE.finditer(unicodedata.normalize("NFKC", text)))
    return {
        surface.replace(",", "").replace(".", ""): float(surface.replace(",", "")) for surface in surfaces
    }


def derived_numbers(text: str, passage: str) -> Check:
    given = list(_values(passage).values())
    written = _values(text)
    derivable = {round(result, 1) for a in given for b in given for result in _results(a, b)}
    invented = sorted(
        number
        for number in numbers(text) - numbers(passage)
        if number not in written or round(written[number], 1) not in derivable
    )
    return Check(name="numbers", passed=not invented, detail=", ".join(invented) or None)


def final_answer(solution: str, answer: str) -> Check:
    lines = [line for line in solution.splitlines() if line.strip()]
    wanted = match_key(answer).key
    passed = bool(wanted) and bool(lines) and wanted in match_key(lines[-1]).key
    return Check(name="final_answer", passed=passed, detail=None if passed else answer[:_DETAIL] or None)


def hidden(question: str, entity: str) -> Check:
    named = match_key(entity).key in match_key(question).key
    return Check(name="hidden", passed=not named, detail=entity[:_DETAIL] if named else None)


def bridge_evidence(
    quotes: Sequence[tuple[int, str]], first: MatchKey, second: MatchKey
) -> tuple[Check, tuple[Evidence, ...], tuple[Evidence, ...]]:
    found: tuple[list[Evidence], list[Evidence]] = ([], [])
    for number, quote in quotes:
        if number not in {1, 2}:
            return Check(name="evidence", passed=False, detail=f"no passage {number}"), (), ()
        check, located = evidence([quote], first if number == 1 else second)
        if not check.passed:
            return check, (), ()
        found[number - 1].extend(located)
    counts = [len(side) for side in found]
    if not all(1 <= count <= MAX_QUOTES for count in counts):
        detail = f"{counts[0]} and {counts[1]} quotes; 1 to 3 of each passage are needed"
        return Check(name="evidence", passed=False, detail=detail), (), ()
    return Check(name="evidence", passed=True, detail=None), tuple(found[0]), tuple(found[1])


def entities(text: str, pair: tuple[str, str]) -> Check:
    key = match_key(text).key
    missing = [entity for entity in pair if match_key(entity).key not in key]
    return Check(name="entities", passed=not missing, detail=", ".join(missing) or None)


def unique(text: str, seen: set[str]) -> Check:
    key = match_key(text).key
    repeated = key in seen
    seen.add(key)
    return Check(name="unique", passed=not repeated, detail=None)


_BBOX_SCALE = 1000.0
_BBOX_FLOAT_HINT = 10.0


def _normalize_bbox_coords(coords: Sequence[float]) -> tuple[float, float, float, float]:
    left, top, right, bottom = (float(value) for value in coords)
    values = (left, top, right, bottom)
    if (
        all(math.isfinite(value) and 0.0 <= value <= _BBOX_SCALE for value in values)
        and max(values) > _BBOX_FLOAT_HINT
    ):
        return (
            left / _BBOX_SCALE,
            top / _BBOX_SCALE,
            right / _BBOX_SCALE,
            bottom / _BBOX_SCALE,
        )
    return values


def visual_bbox(coords: Sequence[float]) -> tuple[Check, NormBBox | None]:
    if len(coords) != 4:  # noqa: PLR2004
        return Check(name="visual_bbox", passed=False, detail=f"expected 4 coords, got {len(coords)}"), None
    left, top, right, bottom = _normalize_bbox_coords(coords)
    try:
        box = NormBBox(l=left, t=top, r=right, b=bottom)
    except ValueError as error:
        return Check(name="visual_bbox", passed=False, detail=str(error)[:_DETAIL]), None
    if box.area <= 0.0:
        return Check(name="visual_bbox", passed=False, detail="zero-area bounding box"), None
    return Check(name="visual_bbox", passed=True, detail=None), box


def visual_evidence(
    items: Sequence[tuple[str, Sequence[float] | None, str | None]],
    valid_assets: Collection[str],
) -> tuple[Check, tuple[VisualEvidence, ...]]:
    if not items:
        return Check(name="visual_evidence", passed=False, detail="no visual evidence"), ()
    parsed: list[VisualEvidence] = []
    for sha, raw_box, label in items:
        if sha not in valid_assets:
            return Check(name="visual_evidence", passed=False, detail=f"unknown asset: {sha[:16]}"), ()
        box: NormBBox | None = None
        if raw_box is not None:
            box_check, box = visual_bbox(raw_box)
            if not box_check.passed:
                return Check(name="visual_evidence", passed=False, detail=box_check.detail), ()
        try:
            parsed.append(VisualEvidence(asset_sha256=sha, bbox=box, label=label))
        except ValueError as error:
            return Check(name="visual_evidence", passed=False, detail=str(error)[:_DETAIL]), ()
    return Check(name="visual_evidence", passed=True, detail=None), tuple(parsed)


def code_syntax(code: str, fmt: str) -> Check:
    stripped = code.strip()
    if not stripped:
        return Check(name="code_syntax", passed=False, detail="empty code")
    if fmt == "matplotlib":
        try:
            ast.parse(stripped)
        except SyntaxError as error:
            return Check(name="code_syntax", passed=False, detail=str(error)[:_DETAIL])
        return Check(name="code_syntax", passed=True, detail=None)
    markers = {"svg": "<svg", "html": "<", "latex": "\\", "mermaid": "\n"}
    expected = markers.get(fmt)
    if expected is not None and expected not in stripped:
        return Check(name="code_syntax", passed=False, detail=f"missing {fmt} structure")
    return Check(name="code_syntax", passed=True, detail=None)
