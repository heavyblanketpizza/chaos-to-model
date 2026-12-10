import json
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

from chaos_to_model.core.curation import FigureKind
from chaos_to_model.core.errors import InvalidOutputError
from chaos_to_model.text import normalize

PROMPT_VERSION = 1

SYSTEM = """\
You turn one figure from a document into text for a training corpus. Its readers never see the figure: they \
read only what you write. The figure was cut from a page of a book, a report, or an ebook.

Reply with the figure's kind and a description of it.
- chart: a plot of data, such as bars, lines, a pie, areas, or points. Its values are read separately, so \
name none: say in one or two sentences what it plots, over what, and the trend or comparison it shows.
- table: rows and columns of words or numbers set as an image. Its cells are read separately: say in one \
sentence what it lists.
- diagram: a schematic, flowchart, timeline, cross-section, labelled drawing, or technical figure. Say what \
it shows, its parts and their labels, and how they connect.
- map: say what area it shows and what it marks.
- photograph, or illustration (a drawing, painting, cartoon, or comic panel): say who or what is shown, what \
they are doing, and where, with the details a reader needs to picture it, in two to four sentences. Quote \
exactly any other words it shows, such as a sign or a label.
- decoration: a logo, icon, ornament, border, signature, stamp, or a blank or unreadable image. Leave the \
description empty.

Describe only what can be seen. Do not guess at names, places, dates, or intentions that the figure, its \
caption, and its text do not give. Write plain sentences, with no list, no markup, and no opening such as \
"This image shows".

You may be told the text printed on the figure, as already transcribed. On a photograph or an illustration \
it is the page's own, such as a story line or a speech bubble, and is in the corpus already: never quote it, \
restate it, or say what it reads or where it is; describe the picture around it. On a chart, a table, a \
diagram, or a map it is the figure's own: use its title and labels to say what the figure shows."""

REPLY_SCHEMA: Mapping[str, Any] = MappingProxyType(
    {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": [kind.value for kind in FigureKind]},
            "description": {"type": "string"},
        },
        "required": ["kind", "description"],
        "additionalProperties": False,
    }
)

_LANGUAGES: Mapping[str, str] = MappingProxyType(
    {
        "en": "English", "ko": "Korean", "ja": "Japanese", "zh": "Chinese", "zh-Hans": "Simplified Chinese",
        "zh-Hant": "Traditional Chinese", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
        "pt": "Portuguese", "ru": "Russian", "nl": "Dutch", "sv": "Swedish", "da": "Danish",
        "nb": "Norwegian", "fi": "Finnish", "pl": "Polish", "cs": "Czech", "uk": "Ukrainian", "el": "Greek",
        "tr": "Turkish",
        "ar": "Arabic", "he": "Hebrew", "fa": "Persian", "hi": "Hindi", "bn": "Bengali", "th": "Thai",
        "vi": "Vietnamese", "id": "Indonesian", "ms": "Malay",
    }
)  # fmt: skip
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_SENTENCE = re.compile(r"""[^.!?。！？]*[.!?。！？]+["'”’)\]」』]*\s*|[^.!?。！？]+$""")  # noqa: RUF001
_REPEATED = 8
_OPENING = re.compile(
    r"^(?:this|the)\s+(?:image|picture|figure|photo(?:graph)?|illustration|drawing|chart|graph|diagram|map)"
    r"\s+(?:shows|depicts|illustrates|presents|portrays)\s+",
    re.IGNORECASE,
)


def without_printed(description: str, printed: Sequence[str]) -> str:
    texts = [text for text in map(normalize, printed) if len(text) >= _REPEATED]
    if not texts:
        return description
    sentences = (sentence.strip() for sentence in _SENTENCE.findall(description))
    return " ".join(
        sentence
        for sentence in sentences
        if sentence and not any(text in normalize(sentence) for text in texts)
    )


def language_name(tag: str) -> str:
    return _LANGUAGES.get(tag) or _LANGUAGES.get(tag.partition("-")[0]) or f"the language tagged {tag}"


def request_text(*, caption: str, printed: Sequence[str], language: str | None) -> str:
    lines: list[str] = []
    if caption.strip():
        lines.append(f"Its caption: {caption.strip()}")
    if texts := [text.strip() for text in printed if text.strip()]:
        lines.append("Text printed in it, already transcribed: " + " / ".join(texts))
    lines.append(
        f"Write the description in {language_name(language)}."
        if language
        else "Write the description in the language of its caption or printed text, else in English."
    )
    return "\n".join(lines)


def parse_reply(content: str) -> tuple[FigureKind, str]:
    found = _OBJECT.search(content)
    try:
        reply: object = json.loads(found[0] if found else content)
    except json.JSONDecodeError:
        raise InvalidOutputError(f"the describer's reply is not JSON: {content[:200]!r}") from None
    if not isinstance(reply, dict):
        raise InvalidOutputError(f"the describer's reply is not a JSON object: {content[:200]!r}")
    fields = cast("dict[str, object]", reply)
    kind, description = fields.get("kind"), fields.get("description")
    kinds = {figure.value for figure in FigureKind}
    if not isinstance(kind, str) or kind not in kinds or not isinstance(description, str):
        raise InvalidOutputError(f"the describer's reply breaks its schema: {content[:200]!r}")
    figure = FigureKind(kind)
    if figure is FigureKind.DECORATION:
        return figure, ""
    text = description.strip()
    plain = _OPENING.sub("", text)
    return figure, plain[:1].upper() + plain[1:] if plain != text else text
