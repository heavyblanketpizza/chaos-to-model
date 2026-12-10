import re
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

_SOURCE = r"(?:passage|text|excerpt|document|figure|chart|image|table|diagram|graph)"
_FR_SOURCE = (
    r"(?:passages?|textes?|extraits?|documents?|figures?|graphiques?|images?|tableaux?|"
    r"sch[ée]mas?|diagrammes?|illustrations?)"
)
_FR_CLAUSE_BREAK = r"\b(?:que\b|qu['\u2019]|qui\b|dont\b|où\b)"
REFUSAL = re.compile(
    rf"\b{_SOURCE}\b[^.!?]{{0,120}}\b(?:does|do|did)(?:\s+not|n't)\s+(?:say|state|mention|specify|provide|indicate|contain|show|depict)"
    rf"|\bnot\s+(?:mentioned|stated|specified|provided|given|discussed|shown|depicted)\s+in\s+the\s+{_SOURCE}"
    rf"|\b{_SOURCE}\s+(?:provides|gives|contains|offers|has|shows)\s+no\s+information"
    rf"|\bcannot\s+be\s+determined\s+from\s+the\s+{_SOURCE}"
    r"|^\s*there\s+is\s+no\s+information\b"
    rf"|\b{_FR_SOURCE}\b(?:\s+(?:que\b|qu['\u2019]))?(?:(?!{_FR_CLAUSE_BREAK})[^.!?;:]){{0,60}}"
    r"\b(?:ne\s+(?:le\s+|la\s+|l['\u2019]|les\s+)?|n['\u2019])"
    r"(?:contient|contiennent|mentionne|mentionnent|pr[ée]cise|pr[ée]cisent|indique|indiquent|"
    r"fournit|fournissent|montre|montrent|donne|donnent|dit|disent)\s+(?:pas|aucune?|rien)\b"
    r"|\b(?:n['\u2019]est|ne\s+sont)\s+pas\s+(?:mentionn[ée]e?s?|indiqu[ée]e?s?|pr[ée]cis[ée]e?s?|"
    r"fournie?s?|donn[ée]e?s?|montr[ée]e?s?|repr[ée]sent[ée]e?s?)\s+(?:dans|sur)\s+"
    rf"(?:(?:le|la|les|ce|cet|cette|ces)\s+|l['\u2019]){_FR_SOURCE}\b"
    rf"|\bimpossible\s+de\s+(?:d[ée]terminer|savoir|conclure)[^.!?]{{0,80}}\b{_FR_SOURCE}\b"
    rf"|\baucune\s+information\b[^.!?]{{0,80}}\b{_FR_SOURCE}\b"
    r"|(?:지문|본문|그림|표|도표)[^.]{0,20}(?:나와\s*있지\s*않|언급되지\s*않|표시되지\s*않|알\s*수\s*없)"
    r"|記載がありません|書かれていません|文中(?:没有|未)提",
    re.IGNORECASE,
)


def refuses(reply: str) -> bool:
    if REFUSAL.search(reply):
        return True
    return any(phrase.rstrip(".。") in reply for phrase in ABSTENTIONS.values())


SPANS = "spans"


class RecipeKind(StrEnum):
    REPHRASE = "rephrase"
    ENTIGRAPH = "entigraph"
    QA = "qa"
    SPA = "spa"
    FOCAL = "focal"
    DIALOGUE = "dialogue"
    SOLVE = "solve"
    BRIDGE = "bridge"
    INTERLEAVED_QA = "interleaved_qa"
    CROSS_MODAL_BRIDGE = "cross_modal_bridge"
    VISUAL_SOLVE = "visual_solve"
    FIGURE_TO_CODE = "figure_to_code"
    VISUAL_GROUND = "visual_ground"
    CONTRASTIVE_ABSTAIN = "contrastive_abstain"


class SpaTemplate(StrEnum):
    KEY_CONCEPTS = "key-concepts"
    MIND_MAP = "mind-map"
    IMPLICATIONS = "implications"
    CRITICAL_QA = "critical-qa"
    CASE_STUDY = "case-study"
    DISCUSSION = "discussion"
    TEACHER = "teacher"


class DialogueRoles(StrEnum):
    TEACHER_STUDENT = "teacher-student"
    LAYMAN_EXPERT = "layman-expert"
    PROBLEM_SOLVING = "problem-solving"
    INTERVIEWER_AUTHOR = "interviewer-author"


class RephraseStyle(StrEnum):
    ENCYCLOPEDIA = "encyclopedia"
    TEXTBOOK = "textbook"
    LECTURE = "lecture"
    FAQ = "faq"
    DIALOGUE = "dialogue"
    PLAIN = "plain"


class QuestionKind(StrEnum):
    FACT = "fact"
    EXPLANATION = "explanation"
    SYNTHESIS = "synthesis"
    APPLICATION = "application"
    COUNTERFACTUAL = "counterfactual"
    CRITIQUE = "critique"


class SetKind(StrEnum):
    SFT = "sft"
    PREFERENCE = "preference"
    RL = "rl"


class Variant(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    DISTRACTOR = "distractor"
    TWIN_NUMBER = "twin_number"
    TWIN_INSERT = "twin_insert"


TWINS = (Variant.TWIN_NUMBER, Variant.TWIN_INSERT)

type Trainer = Literal["trl", "mlx", "mlx-vlm", "verl", "openai"]

ABSTENTIONS: Mapping[str, str] = MappingProxyType(
    {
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
)
