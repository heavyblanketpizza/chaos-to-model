import json

import pytest

from chaos_to_model.core.curation import FigureKind
from chaos_to_model.core.errors import InvalidOutputError
from chaos_to_model.stages.figures.prompt import (
    REPLY_SCHEMA,
    language_name,
    parse_reply,
    request_text,
    without_printed,
)


def test_the_request_names_the_caption_the_printed_text_and_the_language() -> None:
    text = request_text(caption="Figure 1. A bear.", printed=["BOOM!", "Help me!"], language="ko")
    assert "Figure 1. A bear." in text
    assert "BOOM!" in text
    assert "Help me!" in text
    assert "already transcribed" in text
    assert text.endswith("Write the description in Korean.")


def test_a_request_with_nothing_to_go_on_asks_for_the_figures_own_language() -> None:
    text = request_text(caption="", printed=[], language=None)
    assert "Caption" not in text
    assert "transcribed" not in text
    assert "English" in text


def test_the_schema_offers_every_kind_and_nothing_else() -> None:
    assert REPLY_SCHEMA["properties"]["kind"]["enum"] == [kind.value for kind in FigureKind]
    assert REPLY_SCHEMA["required"] == ["kind", "description"]
    assert REPLY_SCHEMA["additionalProperties"] is False


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            '{"kind": "photograph", "description": "A bear under an oak."}',
            ("photograph", "A bear under an oak."),
        ),
        ('{"kind": "illustration", "description": "This image shows a bear."}', ("illustration", "A bear.")),
        ('{"kind": "chart", "description": "The figure depicts rainfall."}', ("chart", "Rainfall.")),
        (
            '```json\n{"kind": "map", "description": "Seoul and its rivers."}\n```',
            ("map", "Seoul and its rivers."),
        ),
        ('{"kind": "decoration", "description": "A floral border."}', ("decoration", "")),
        ('{"kind": "diagram", "description": "  두 개의 원.  "}', ("diagram", "두 개의 원.")),
    ],
)
def test_parse_reply(content: str, expected: tuple[str, str]) -> None:
    kind, description = parse_reply(content)
    assert (kind.value, description) == expected


@pytest.mark.parametrize(
    "content",
    [
        "a bear",
        json.dumps({"kind": "sculpture", "description": "x"}),
        json.dumps({"kind": "map"}),
        json.dumps({"kind": "map", "description": 3}),
        "[1, 2]",
    ],
)
def test_parse_reply_refuses_what_its_schema_does_not_allow(content: str) -> None:
    with pytest.raises(InvalidOutputError):
        parse_reply(content)


def test_a_sentence_repeating_the_printed_text_is_left_out() -> None:
    story = "Little Bear found a red balloon in the old oak tree."
    description = f'A bear stands under a tree. The text at the top reads, "{story}" The sun is yellow.'
    assert without_printed(description, [story]) == "A bear stands under a tree. The sun is yellow."
    korean = '곰이 나무 아래 서 있다. 그림 위에는 "작은 곰은 빨간 풍선을 찾았다"라고 적혀 있다.'
    assert without_printed(korean, ["작은 곰은 빨간 풍선을 찾았다"]) == "곰이 나무 아래 서 있다."


def test_a_short_printed_text_leaves_a_description_as_it_is() -> None:
    description = 'A speech bubble above the dog says "BOOM!" in red letters.'
    assert without_printed(description, ["BOOM!"]) == description


@pytest.mark.parametrize(
    ("tag", "name"),
    [
        ("ko", "Korean"),
        ("en-GB", "English"),
        ("zh-Hans", "Simplified Chinese"),
        ("zh-Hant", "Traditional Chinese"),
        ("tlh", "the language tagged tlh"),
    ],
)
def test_a_language_is_named_in_english_or_by_its_tag(tag: str, name: str) -> None:
    assert language_name(tag) == name
