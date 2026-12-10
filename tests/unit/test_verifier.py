import ast
import subprocess
import sys
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.export import verifier
from chaos_to_model.text import match_key


def test_a_reply_scores_when_it_is_the_answer_whatever_its_punctuation() -> None:
    assert verifier.score('"1876."', "1876") == 1.0
    assert verifier.score("Thirty-Six Pamphlets!", "thirty six pamphlets") == 1.0
    assert verifier.score("1877", "1876") == 0.0
    assert verifier.score("It was 1876.", "1876") == 0.0, "exact: the reply is the answer, nothing more"
    assert verifier.score("", "") == 0.0, "an empty answer rewards nothing"


def test_reward_takes_plain_and_conversational_completions() -> None:
    completions = [
        "1876",
        [{"role": "assistant", "content": "36 pamphlets"}],
        [{"role": "assistant", "content": "no"}],
    ]
    rewards = verifier.reward(completions, answer=["1876", "36 pamphlets", "yes"], prompts=["ignored"] * 3)
    assert rewards == [1.0, 1.0, 0.0]


@given(st.text())
def test_the_verifier_keys_text_as_the_short_answer_check_does(text: str) -> None:
    assert verifier.key(text) == match_key(text).key


def test_the_verifier_runs_with_the_standard_library_alone(tmp_path: Path) -> None:
    copy = tmp_path / "verifier.py"
    copy.write_bytes(Path(verifier.__file__).read_bytes())
    script = (
        "import sys; sys.path[:0] = ['.']; import verifier; "
        "print(verifier.score('1876.', '1876'), verifier.VERIFIER)"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert done.stdout.split() == ["1.0", "c2m.exact/1"], done.stderr


def test_the_verifier_parses_under_the_oldest_python_trl_supports() -> None:
    source = Path(verifier.__file__).read_text()
    ast.parse(source, feature_version=(3, 9))
    assert "from __future__ import annotations" in source, "annotations must not be evaluated on Python 3.9"
