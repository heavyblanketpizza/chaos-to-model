from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.synthesis import DialogueRoles, QuestionKind, RecipeKind, RephraseStyle, SpaTemplate

PROMPT_VERSION: Mapping[RecipeKind, int] = MappingProxyType(
    {
        RecipeKind.REPHRASE: 1,
        RecipeKind.ENTIGRAPH: 1,
        RecipeKind.QA: 3,
        RecipeKind.SPA: 1,
        RecipeKind.FOCAL: 1,
        RecipeKind.DIALOGUE: 1,
        RecipeKind.SOLVE: 1,
        RecipeKind.BRIDGE: 1,
        RecipeKind.INTERLEAVED_QA: 2,
        RecipeKind.CROSS_MODAL_BRIDGE: 2,
        RecipeKind.VISUAL_SOLVE: 2,
        RecipeKind.FIGURE_TO_CODE: 1,
        RecipeKind.VISUAL_GROUND: 3,
        RecipeKind.CONTRASTIVE_ABSTAIN: 2,
    }
)

SYSTEM = (
    "You write training data from one passage of a document. Use only what the passage states: never add a "
    "fact, name, number, or date it does not contain. Write in the passage's language. Reply with only what "
    "the task asks for, with no preamble and no comment."
)

MULTIMODAL_SYSTEM = (
    "You write multimodal training data from a document passage together with its attached figure, chart, "
    "table, or diagram image(s). Ground every claim strictly in the attached image(s) and surrounding prose; "
    "never invent facts or numbers absent from both. Write in the passage's language. Reply only with the "
    "requested JSON, with no preamble and no commentary."
)

STYLES: Mapping[RephraseStyle, str] = MappingProxyType(
    {
        RephraseStyle.ENCYCLOPEDIA: "a neutral encyclopedia article",
        RephraseStyle.TEXTBOOK: "a textbook section that teaches the material step by step",
        RephraseStyle.LECTURE: "lecture notes with short headings and bullet points",
        RephraseStyle.FAQ: "a list of questions a reader might ask, each followed by its answer",
        RephraseStyle.DIALOGUE: "a conversation in which a student asks questions and a teacher explains",
        RephraseStyle.PLAIN: "a plain explanation for a reader new to the subject",
    }
)

QUESTIONS: Mapping[QuestionKind, str] = MappingProxyType(
    {
        QuestionKind.FACT: "a question about a specific fact the passage states",
        QuestionKind.EXPLANATION: (
            "a question asking why or how something happens, which the passage explains"
        ),
        QuestionKind.SYNTHESIS: (
            "a question whose answer needs two or more separate statements of the passage, combined"
        ),
        QuestionKind.APPLICATION: (
            "a question that asks the reader to apply what the passage states to a new case the passage does "
            "not mention, whose answer follows from the passage alone"
        ),
        QuestionKind.COUNTERFACTUAL: (
            "a question asking what the passage's reasoning would imply if one stated condition were "
            "different, answerable by following the passage's own logic"
        ),
        QuestionKind.CRITIQUE: (
            "a question that presents a plausible but mistaken reading of the passage and asks what the "
            "passage says that corrects it"
        ),
    }
)

FAITHFUL = "Use only what the passage states; add no fact, name, number or date it does not contain."

SPA_TEMPLATES: Mapping[SpaTemplate, str] = MappingProxyType(
    {
        SpaTemplate.KEY_CONCEPTS: (
            "a list of the key concepts the passage presents, each followed by what the passage says about it"
        ),
        SpaTemplate.MIND_MAP: (
            "a mind map as an indented outline: the passage's central idea first, then the ideas it branches "
            "into, each with the passage's details beneath it"
        ),
        SpaTemplate.IMPLICATIONS: (
            "an account of the implications of the passage's main claims: what follows from each of them, by "
            "the passage's own reasoning"
        ),
        SpaTemplate.CRITICAL_QA: (
            "five to eight questions a critical reader would ask of the passage, each followed by the answer "
            "the passage gives"
        ),
        SpaTemplate.CASE_STUDY: (
            "a case study that works through the passage's material as an example, explaining each step with "
            "what the passage states"
        ),
        SpaTemplate.DISCUSSION: (
            "a discussion between two readers who work through the passage together, each pointing out what "
            "the other missed"
        ),
        SpaTemplate.TEACHER: (
            "a teacher's explanation of the passage for a student new to the subject, building each point on "
            "the one before"
        ),
    }
)

ROLES: Mapping[DialogueRoles, str] = MappingProxyType(
    {
        DialogueRoles.TEACHER_STUDENT: "a student asks a teacher about what the passage says",
        DialogueRoles.LAYMAN_EXPERT: "a curious layperson questions an expert on the passage's subject",
        DialogueRoles.PROBLEM_SOLVING: (
            "two people solve a problem together with what the passage states, one of them knowing the "
            "passage well and the other not"
        ),
        DialogueRoles.INTERVIEWER_AUTHOR: "an interviewer questions the passage's author about what it says",
    }
)

FOCAL = (
    "Rewrite the whole passage in your own words so that it leads a reader, step by step, to the answer of "
    "this question: {question} Keep everything the passage says, add nothing it does not contain, and do not "
    "copy its sentences word for word. Reply in JSON with "
    '"rewrite", the rewritten passage, and "answer", the question\'s answer in one to three sentences. '
    'Write in the passage\'s language. The reply\'s shape: {"rewrite": "…", "answer": "…"}'
)


def object_schema(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": dict(properties),
        "required": list(properties),
        "additionalProperties": False,
    }


FOCAL_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema({"rewrite": {"type": "string"}, "answer": {"type": "string"}})
)

PROCEDURE = (
    "Does the passage state a procedure, a rule, a calculation, or an argument with steps, one a reader "
    'could follow to solve a problem? Reply in JSON: {"has_procedure": true} or {"has_procedure": false}'
)

PROCEDURE_SCHEMA: Mapping[str, Any] = MappingProxyType(object_schema({"has_procedure": {"type": "boolean"}}))

SOLVE = (
    "The passage states a procedure, a rule, a calculation, or an argument with steps. Pose a problem it "
    "solves, using only the facts and numbers the passage states, then work the problem step by step and "
    'state the final answer. Reply in JSON with "problem"; "solution", the steps one to a line, its last '
    'line stating the final answer; "final_answer", the answer alone, a word, number, or short phrase; and '
    '"evidence", a list of one to three sentences copied exactly from the passage that state the procedure. '
    "Write in the passage's language. The reply's shape: "
    '{"problem": "…", "solution": "…", "final_answer": "…", "evidence": ["…"]}'
)

SOLVE_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "problem": {"type": "string"},
            "solution": {"type": "string"},
            "final_answer": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        }
    )
)

BRIDGE_QUESTIONS = (
    "Passage 1 and Passage 2 both mention {entity}. Write two questions about {entity}: the first answerable "
    "from Passage 1 alone, the second from Passage 2 alone. Write them in the passages' language. Reply in "
    'JSON: {"first": "…", "second": "…"}'
)

BRIDGE = (
    "Passage 1 and Passage 2 both mention {entity}. These questions ask about it, one of each passage:\n"
    "1. {first}\n2. {second}\nFuse them into one question that does not name {entity} and whose answer needs "
    'both passages. Reply in JSON with "question"; "answer", a complete answer in one to three sentences; '
    '"short_answer", one short phrase copied exactly and contiguously from one passage that answers the '
    'question; "evidence", a list of quotes, each {"passage": 1 or 2, "quote": a sentence copied exactly '
    'from that passage}, at least one from each passage; and "rationale", two to four sentences that reach '
    "the answer, each claim followed by the words of a passage it rests on, quoted exactly between « and ». "
    "Write in the passages' language. The reply's shape: "
    '{"question": "…", "answer": "…", "short_answer": "…", "evidence": [{"passage": 1, "quote": "…"}, '
    '{"passage": 2, "quote": "…"}], "rationale": "… «…» …"}'
)

BRIDGE_QUESTIONS_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema({"first": {"type": "string"}, "second": {"type": "string"}})
)

BRIDGE_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "short_answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "evidence": {
                "type": "array",
                "items": object_schema(
                    {"passage": {"type": "integer", "enum": [1, 2]}, "quote": {"type": "string"}}
                ),
                "minItems": 2,
                "maxItems": 6,
            },
            "rationale": {"type": "string"},
        }
    )
)

RELATION = (
    "Write one or two paragraphs explaining how {a} and {b} relate, as the passage discusses them. Use only "
    "what the passage says. Write in the passage's language."
)

QA_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "short_answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "evidence": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        }
    )
)

QA_RATIONALE_SCHEMA: Mapping[str, Any] = MappingProxyType(
    {
        **QA_SCHEMA,
        "properties": {**QA_SCHEMA["properties"], "rationale": {"type": "string"}},
        "required": [*QA_SCHEMA["required"], "rationale"],
    }
)


def listing_schema(key: str, limit: int) -> dict[str, Any]:
    return object_schema({key: {"type": "array", "items": {"type": "string"}, "maxItems": limit}})


def user_message(passage: str, task: str) -> str:
    return f"Passage:\n\n{passage}\n\n---\n\n{task}"


def bridge_message(first: str, second: str, task: str) -> str:
    return f"Passage 1:\n\n{first}\n\nPassage 2:\n\n{second}\n\n---\n\n{task}"


def bridge_questions_task(entity: str) -> str:
    return BRIDGE_QUESTIONS.replace("{entity}", entity)


def bridge_task(entity: str, first: str, second: str) -> str:
    return BRIDGE.replace("{first}", first).replace("{second}", second).replace("{entity}", entity)


def rephrase_task(style: RephraseStyle) -> str:
    return (
        f"Rewrite the passage as {STYLES[style]}. Keep every fact, name, number, and date it states, and add "
        "none. Do not copy its sentences word for word. Write in the passage's language."
    )


def entities_task(limit: int) -> str:
    return (
        f"List up to {limit} salient entities the passage discusses: people, places, organizations, works, "
        "events, concepts, and terms, each written exactly as it appears in the passage. "
        'Reply in JSON: {"entities": [...]}.'
    )


def relation_task(a: str, b: str) -> str:
    return RELATION.replace("{a}", a).replace("{b}", b)


def qa_task(kind: QuestionKind, *, rationale: bool = False) -> str:
    reasons = (
        '; and "rationale", two to five sentences that reach the answer, each claim followed by the words of '
        "the passage it rests on, quoted exactly between « and »"
        if rationale
        else ""
    )
    shape = ', "rationale": "… «…» …"' if rationale else ""
    return (
        f"Write {QUESTIONS[kind]}, which a reader can answer from the passage alone. Reply in JSON with "
        '"question"; "answer", a complete answer in one to three sentences; "short_answer", one short phrase '
        "copied exactly and contiguously from the passage that answers the question, or null when no single "
        f'phrase does; {"" if rationale else "and "}"evidence", a list of one to three sentences copied '
        "exactly from the passage that "
        f"support the answer{reasons}. Write the question and the answer in the passage's language. The "
        'reply\'s shape: {"question": "…", "answer": "…", "short_answer": "…", "evidence": ["…"]'
        f"{shape}}}"
    )


def spa_task(template: SpaTemplate) -> str:
    return f"From the passage, write {SPA_TEMPLATES[template]}. {FAITHFUL} Write in the passage's language."


def questions_task(count: int) -> str:
    return (
        f"List {count} distinct questions a careful reader would ask of the passage, each answerable from "
        "the passage alone, in the passage's language. Reply in JSON: "
        '{"questions": ["…"]}'
    )


def focal_task(question: str) -> str:
    return FOCAL.replace("{question}", question)


def dialogue_task(roles: DialogueRoles) -> str:
    return (
        f"Write a dialogue of eight to sixteen turns in which {ROLES[roles]}. The one who knows less asks; "
        "the one who knows more explains, using only what the passage states, and corrects the asker's "
        "mistaken guesses. Begin each turn on a new line with the speaker's name and a colon. Write in the "
        "passage's language."
    )


def prompt_id(kind: RecipeKind, task: str) -> str:
    return digest_of({"kind": kind.value, "version": PROMPT_VERSION[kind], "system": SYSTEM, "task": task})


_VISUAL_EVIDENCE_ITEM = object_schema(
    {
        "image_index": {"type": "integer"},
        "bbox": {
            "anyOf": [
                {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                {"type": "null"},
            ]
        },
        "label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    }
)

VISUAL_QA_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "short_answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            "visual_evidence": {
                "type": "array",
                "items": _VISUAL_EVIDENCE_ITEM,
                "minItems": 1,
                "maxItems": 4,
            },
        }
    )
)

VISUAL_SOLVE_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "problem": {"type": "string"},
            "solution": {"type": "string"},
            "final_answer": {"type": "string"},
            "visual_evidence": {
                "type": "array",
                "items": _VISUAL_EVIDENCE_ITEM,
                "minItems": 1,
                "maxItems": 4,
            },
        }
    )
)

FIGURE_TO_CODE_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "format": {"type": "string", "enum": ["matplotlib", "mermaid", "svg", "latex", "html"]},
            "code": {"type": "string"},
            "summary": {"type": "string"},
        }
    )
)

VISUAL_GROUND_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "image_index": {"type": "integer"},
            "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "label": {"type": "string"},
        }
    )
)

CONTRASTIVE_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "short_answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "unanswerable_question": {"type": "string"},
            "abstention_reply": {"type": "string"},
            "visual_evidence": {
                "type": "array",
                "items": _VISUAL_EVIDENCE_ITEM,
                "minItems": 1,
                "maxItems": 4,
            },
        }
    )
)


_LANG_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "ko": "Korean",
        "ja": "Japanese",
        "zh": "Chinese",
        "fr": "French",
        "de": "German",
        "es": "Spanish",
        "it": "Italian",
        "pt": "Portuguese",
        "ru": "Russian",
        "ar": "Arabic",
        "en": "English",
    }
)


def _language_clause(
    language: str | None, *, target: str = "every question, answer, and short_answer"
) -> str:
    if not language or language == "und":
        return f" Write {target} in the exact language of the passage."
    name = _LANG_NAMES.get(language, language)
    if language == "en":
        return f" Write {target} in English."
    return f" Write {target} strictly in {name} ({language}), NOT English."


def _image_range(asset_ids: tuple[str, ...]) -> str:
    return "image_index 1" if len(asset_ids) == 1 else f"1-based image_index 1..{len(asset_ids)}"


def interleaved_qa_task(asset_ids: tuple[str, ...], *, language: str | None = None) -> str:
    idx = _image_range(asset_ids)
    return (
        f"Inspect the attached image(s) ({idx}) alongside the passage. Write a question that requires "
        "reading the attached figure(s) and cannot be answered from the prose alone. Put ONLY exact verbatim "
        "sentences copied from the passage in evidence if you use prose facts, or [] when answering from the "
        f"figure alone. Cite each visual region in visual_evidence using {idx} and normalized "
        "[x1, y1, x2, y2] coordinates in [0.0, 1.0] (e.g. [0.12, 0.25, 0.68, 0.74])."
        f"{_language_clause(language)}"
    )


def cross_modal_bridge_task(asset_ids: tuple[str, ...], *, language: str | None = None) -> str:
    idx = _image_range(asset_ids)
    return (
        f"Combine one fact stated only in the prose with one value or feature visible only in the attached "
        f"image(s) ({idx}). In evidence, put ONLY exact verbatim sentences copied from the passage (never "
        f"describe the figure in evidence). Cite the visual region in visual_evidence using {idx} and "
        "normalized [x1, y1, x2, y2] coordinates in [0.0, 1.0] (e.g. [0.12, 0.25, 0.68, 0.74])."
        f"{_language_clause(language)}"
    )


def visual_solve_task(asset_ids: tuple[str, ...], *, language: str | None = None) -> str:
    idx = _image_range(asset_ids)
    return (
        f"Pose one quantitative or step-by-step reasoning problem with a single concise final answer "
        f"grounded in the attached figure(s) ({idx}) and passage. Show each calculation step in solution, "
        "end solution with a final line containing the exact final_answer string, and cite visual_evidence "
        f"using {idx} and normalized [x1, y1, x2, y2] coordinates in [0.0, 1.0] "
        f"(e.g. [0.12, 0.25, 0.68, 0.74]).{_language_clause(language)}"
    )


def figure_to_code_task(asset_ids: tuple[str, ...], *, language: str | None = None) -> str:
    idx = _image_range(asset_ids)
    return (
        f"Reconstruct the attached figure, chart, diagram, or table ({idx}) as clean executable code "
        "(matplotlib, mermaid, svg, latex, or html) capturing its data, labels, and layout faithfully, plus "
        f"a one-sentence summary.{_language_clause(language, target='the summary')}"
    )


def visual_ground_task(asset_ids: tuple[str, ...], *, language: str | None = None) -> str:
    idx = _image_range(asset_ids)
    target = (
        "in the attached image"
        if len(asset_ids) == 1
        else f"in a specific attached image ({idx}, naming that image number in the question)"
    )
    return (
        f"Write a bounding-box localization question asking where a specific named component, curve, "
        f"callout, specimen part, or table cell appears {target} (for example, 'Locate the ...' or "
        "'Where is the ...?'; do not ask 'what' or 'which' questions whose answer is a text label). "
        f"Return its {idx}, normalized top-left bounding box [x1, y1, x2, y2] in [0.0, 1.0] "
        f"(e.g. [0.12, 0.25, 0.68, 0.74]), its label, and a concise grounded description of that region."
        f"{_language_clause(language)}"
    )


def contrastive_abstain_task(asset_ids: tuple[str, ...], *, language: str | None = None) -> str:
    idx = _image_range(asset_ids)
    return (
        f'From the attached image(s) ({idx}) and passage, reply in JSON with: "question", "answer", and '
        '"short_answer" containing ONLY one answerable visual question and its grounded answer (do not '
        'include the unanswerable question or abstention in those fields); "unanswerable_question" and '
        '"abstention_reply" containing ONLY a closely related unanswerable question about a metric, time '
        "period, or category NOT depicted and a concise abstention stating that the figure does not provide "
        f'that information; and "visual_evidence" citing {idx} with normalized [x1, y1, x2, y2] coordinates '
        f"in [0.0, 1.0] (e.g. [0.12, 0.25, 0.68, 0.74]).{_language_clause(language)}"
    )


def multimodal_prompt_id(kind: RecipeKind, task: str) -> str:
    return digest_of(
        {"kind": kind.value, "version": PROMPT_VERSION[kind], "system": MULTIMODAL_SYSTEM, "task": task}
    )
