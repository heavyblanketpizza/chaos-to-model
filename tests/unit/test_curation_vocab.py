from chaos_to_model.core.curation import PII_CLASS, PiiKind, SectionKind, SensitivityLevel
from chaos_to_model.core.synthesis import (
    ABSTENTIONS,
    DialogueRoles,
    QuestionKind,
    RecipeKind,
    RephraseStyle,
    SetKind,
    SpaTemplate,
)


def test_pii_classes_cover_every_kind() -> None:
    assert set(PII_CLASS) == set(PiiKind)


def test_vocabulary_values() -> None:
    assert [level.value for level in SensitivityLevel] == ["public", "personal", "private"]
    assert [kind.value for kind in SectionKind] == ["body", "front", "toc", "index", "references"]


def test_synthesis_vocabulary_values() -> None:
    recipes = [kind.value for kind in RecipeKind]
    assert recipes == [
        "rephrase",
        "entigraph",
        "qa",
        "spa",
        "focal",
        "dialogue",
        "solve",
        "bridge",
        "interleaved_qa",
        "cross_modal_bridge",
        "visual_solve",
        "figure_to_code",
        "visual_ground",
        "contrastive_abstain",
    ]
    styles = [style.value for style in RephraseStyle]
    assert styles == ["encyclopedia", "textbook", "lecture", "faq", "dialogue", "plain"]
    questions = [kind.value for kind in QuestionKind]
    assert questions == ["fact", "explanation", "synthesis", "application", "counterfactual", "critique"]
    assert [template.value for template in SpaTemplate] == [
        "key-concepts",
        "mind-map",
        "implications",
        "critical-qa",
        "case-study",
        "discussion",
        "teacher",
    ]
    roles = [role.value for role in DialogueRoles]
    assert roles == ["teacher-student", "layman-expert", "problem-solving", "interviewer-author"]
    assert [kind.value for kind in SetKind] == ["sft", "preference", "rl"]


def test_abstention_phrases_match_spec() -> None:
    assert ABSTENTIONS == {
        "en": "The passage does not say.",
        "ko": "지문에는 그 내용이 나와 있지 않습니다.",
        "ja": "本文にはその記述がありません。",
        "zh-Hans": "文中没有提到这一点。",
        "zh-Hant": "文中沒有提到這一點。",
        "de": "Der Text sagt das nicht.",
        "fr": "Le texte ne le dit pas.",
        "es": "El texto no lo dice.",
        "it": "Il testo non lo dice.",
        "pt": "O texto não diz isso.",
        "ru": "В тексте об этом не говорится.",  # noqa: RUF001
    }
