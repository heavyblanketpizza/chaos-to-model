import hashlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from chaos_to_model.adapters.signing import generate_key
from chaos_to_model.config import ClusterConfig, WorkspaceConfig
from chaos_to_model.core.rights import RightsStatus
from chaos_to_model.stages.cluster import split_of
from chaos_to_model.workspace import Workspace
from tests.curation import Seed, assert_rights, curate, native, paginated, seed_workspace
from tests.stub_chat import ChatStub

EMAIL = "ada@example.org"
PHONE = "+1 650 253 0000"
BOILERPLATE = "This text is distributed by the Example Archive. Visit the archive for more works like it."
CHAPTER_ONE = " ".join(f"The press in town {i} printed {i * 3 + 12} pamphlets that week." for i in range(14))
CHAPTER_TWO = " ".join(
    f"Readers in district {i} argued about pamphlet {i * 7 + 10} for days." for i in range(14)
)
BOOK = native(
    ("title", "On Presses"),
    "Copyright © 1900 Old Press. ISBN 978-3-16-148410-0",
    ("h1", "Contents"),
    "Chapter One 1. Chapter Two 9.",
    ("h1", "Chapter One"),
    CHAPTER_ONE,
    BOILERPLATE,
    ("h1", "Chapter Two"),
    CHAPTER_TWO,
    ("h1", "Index"),
    "presses, 1; pamphlets, 9",
)
LETTERS = " ".join(
    f"Letter {i} travelled {i * 11 + 20} miles before anyone read it aloud." for i in range(80)
)
ESSAY = native(
    ("h1", "An Essay on Letters"),
    f"{LETTERS} Write to {EMAIL} or call {PHONE} with corrections.",
    BOILERPLATE,
)
NOTES = native(
    " ".join(f"{i + 10}번째 문장은 데이터 합성과 문서의 출처에 관한 이야기입니다." for i in range(30)),
    BOILERPLATE,
)
REPORT = paginated(
    [" ".join(f"Harbor ledger entry {i + 10} lists {i * 4 + 30} crates of tea." for i in range(12))],
    [" ".join(f"Customs record {i + 40} counts {i * 6 + 50} bolts of silk." for i in range(12))],
)
UNKNOWN = native(
    " ".join(f"An essay of unknown origin, paragraph {i + 10}, about typefaces and ink." for i in range(20))
)
SEEDS = {
    "book": Seed(BOOK, media_type="epub"),
    "essay": Seed(ESSAY),
    "notes": Seed(NOTES, media_type="markdown"),
    "report": Seed(REPORT, media_type="pdf", route="standard"),
    "unknown": Seed(UNKNOWN),
}
HELD_OUT = {"book": "validation", "notes": "validation", "unknown": "test"}
_SEED_SEARCH = 100_000


def _held_out_cluster() -> ClusterConfig:
    splits = {"train": 0.5, "validation": 0.25, "test": 0.25}
    if unknown := set(HELD_OUT.values()) - set(splits):
        raise ValueError(f"HELD_OUT names splits the library does not have: {sorted(unknown)}")
    ordered = ClusterConfig(splits=splits).ordered_splits
    works = {name: hashlib.sha256(source.document.encode()).hexdigest() for name, source in SEEDS.items()}
    for seed in range(_SEED_SEARCH):
        if all(split_of(work, seed, ordered) == HELD_OUT.get(name, "train") for name, work in works.items()):
            return ClusterConfig(splits=splits, split_seed=seed)
    raise ValueError(f"no split seed below {_SEED_SEARCH} draws HELD_OUT {HELD_OUT}")


def _cluster_toml(cluster: ClusterConfig) -> str:
    shares = ", ".join(f"{split} = {share}" for split, share in cluster.splits.items())
    return f"[cluster]\nsplits = {{ {shares} }}\nsplit_seed = {cluster.split_seed}\n"


HELD_OUT_CLUSTER = _held_out_cluster()
HELD_OUT_TOML = _cluster_toml(HELD_OUT_CLUSTER)


def synthesis_library(root: Path, config: WorkspaceConfig) -> dict[str, str]:
    names = seed_workspace(root, SEEDS, config=config)
    assert_rights(root, names["book"], RightsStatus.PUBLIC_DOMAIN)
    assert_rights(root, names["essay"], RightsStatus.OPEN_LICENSE, "CC-BY-4.0")
    assert_rights(root, names["notes"], RightsStatus.OPEN_LICENSE, "CC0-1.0")
    assert_rights(root, names["report"], RightsStatus.PUBLIC_DOMAIN)
    assert curate(root, config).exit_code == 0
    return names


_SENTENCE = re.compile(r"(?<=[.!?。])\s+")
_QUESTION_SENTENCE = {
    "specific fact": 0,
    "why or how": 1,
    "two or more": 2,
    "new case": 0,
    "condition were": 1,
    "mistaken reading": 2,
}

type Reply = dict[str, Any]


def passage_of(request: Mapping[str, Any]) -> tuple[str, str]:
    message = str(request["messages"][-1]["content"])
    passage, task = message.removeprefix("Passage:\n\n").split("\n\n---\n\n", 1)
    return passage, task


def _sentences(passage: str) -> list[str]:
    return [sentence for sentence in _SENTENCE.split(passage.replace("\n\n", " ")) if sentence.strip()]


def _reversed(sentence: str) -> str:
    return " ".join(reversed(sentence.rstrip(".!?。").split())) + "."


def grounded(request: Mapping[str, Any]) -> Reply:  # noqa: C901, PLR0911
    if not str(request["messages"][0]["content"]).startswith("You write training data"):
        return {"content": "I do not know."}
    if str(request["messages"][-1]["content"]).startswith("Passage 1:"):
        return _bridged(request)
    passage, task = passage_of(request)
    sentences = _sentences(passage)
    body = " ".join(_reversed(sentence) for sentence in sentences)
    if task.startswith("Rewrite the whole passage in your own words so that it leads"):
        return {"content": json.dumps({"rewrite": body, "answer": sentences[0]}, ensure_ascii=False)}
    if task.startswith(("Rewrite the passage", "From the passage, write")):
        frame = task.split(", write ", 1)[-1].split(".", 1)[0] if task.startswith("From") else ""
        return {"content": f"{body} {frame}".strip()}
    if task.startswith("List") and "distinct questions" in task:
        questions = [_reversed(sentence).rstrip(".") + "?" for sentence in sentences[:3]]
        return {"content": json.dumps({"questions": questions}, ensure_ascii=False)}
    if task.startswith("Does the passage state a procedure"):
        return {"content": json.dumps({"has_procedure": bool(re.search(r"\d{2,}", passage))})}
    if task.startswith("The passage states a procedure"):
        evidence = next(sentence for sentence in sentences if re.search(r"\d{2,}", sentence))
        final = re.findall(r"\d{2,}", evidence)[0]
        solution = f"{_reversed(evidence)}\nThe answer is {final}."
        reply = {
            "problem": _reversed(evidence).rstrip(".") + "?",
            "solution": solution,
            "final_answer": final,
        }
        return {"content": json.dumps({**reply, "evidence": [evidence]}, ensure_ascii=False)}
    if task.startswith("Write a dialogue"):
        frame = task.split(" turns in which ", 1)[1].split(".", 1)[0]
        lines = [_reversed(sentence) for sentence in (sentences * 8)[: max(8, len(sentences))]]
        turns = [f"{('Asker', 'Knower')[index % 2]}: {line}" for index, line in enumerate(lines)]
        return {"content": "\n".join([*turns[:-1], f"{turns[-1]} {frame}"])}
    if task.startswith("List up to"):
        words = [word.strip(".,;:") for word in passage.split()]
        named = list(dict.fromkeys(word for word in words if len(word) >= 5 and word.isalpha()))[:4]
        return {"content": json.dumps({"entities": named}, ensure_ascii=False)}
    if task.startswith("Write one or two paragraphs"):
        a, b = task.split("explaining how ", 1)[1].split(" relate", 1)[0].split(" and ", 1)
        body = " ".join(_reversed(sentence) for sentence in sentences[:3])
        return {"content": f"{a} — {b}. {body}"}
    index = next(index for marker, index in _QUESTION_SENTENCE.items() if marker in task)
    evidence = sentences[min(index, len(sentences) - 1)]
    numbers = re.findall(r"\d{2,}", evidence)
    reply = {
        "question": _reversed(evidence).rstrip(".") + "?",
        "answer": evidence,
        "short_answer": numbers[0] if numbers else None,
        "evidence": [evidence],
    }
    return {"content": json.dumps(reply, ensure_ascii=False)}


def _bridged(request: Mapping[str, Any]) -> Reply:
    message = str(request["messages"][-1]["content"]).removeprefix("Passage 1:\n\n")
    passages, task = message.split("\n\n---\n\n", 1)
    first, second = passages.split("\n\nPassage 2:\n\n", 1)
    one, two = _sentences(first)[0], _sentences(second)[0]
    if "Write two questions" in task:
        return {"content": json.dumps({"first": _reversed(one) + "?", "second": _reversed(two) + "?"})}
    short = next(iter(re.findall(r"\d{2,}", two) or re.findall(r"\d{2,}", one)), two.split()[0])
    reply = {
        "question": "Which number do the two accounts lead to?",
        "answer": f"{one} {two}",
        "short_answer": short,
        "evidence": [{"passage": 1, "quote": one}, {"passage": 2, "quote": two}],
        "rationale": f"The first says «{one.rstrip('.')}». The second says «{two.rstrip('.')}».",
    }
    return {"content": json.dumps(reply, ensure_ascii=False)}


def misbehaving(change: Callable[[Reply], Reply]) -> Callable[[Mapping[str, Any]], Reply]:
    return lambda request: change(grounded(request))


RECIPES = """
[recipes.qa]
kind = "qa"
share = 1.0
samples = 2
kinds = ["fact", "explanation", "synthesis"]

[recipes.rephrase]
kind = "rephrase"
share = 1.0

[recipes.entigraph]
kind = "entigraph"
share = 1.0
samples = 2
"""

T1_TEXTS = """
[recipes.spa]
share = 1.0
samples = 3

[recipes.focal]
share = 1.0
samples = 2
n_questions = 3

[recipes.dialogue]
share = 1.0

[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["spa", "focal", "dialogue"]
max_synthetic_share = 1.0
"""

SOLVE = """
[recipes.solve]
share = 1.0

[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["solve"]
"""

BRIDGE = """
[recipes.bridge]
share = 1.0

[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["bridge"]
"""

RESEARCH_WITHOUT_ENTIGRAPH = """
[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["qa", "rephrase"]
"""


def configure(
    root: Path,
    stub: ChatStub,
    *,
    model: str = "stub/model",
    recipes: str = RECIPES,
    signing_key: Path | None = None,
) -> Workspace:
    key = throwaway_key(root) if signing_key is None else signing_key
    signing = f'[signing]\nkey = "{key}"\n'
    generator = f'[generator]\nbase_url = "{stub.base_url}"\nmodel = "{model}"\n'
    (root / "c2m.toml").write_text(f"{generator}{signing}{recipes}")
    return Workspace.open(root)


def throwaway_key(root: Path) -> Path:
    key = root.parent / "throwaway-keys" / "signing-key.pem"
    if not key.exists():
        generate_key(key)
    return key
