import os
from pathlib import Path

import pytest

from chaos_to_model.adapters.student import ADAPTERS, MlxStudent
from chaos_to_model.config import ProxyConfig
from chaos_to_model.export.sets import RL_INSTRUCTION, SYSTEM

pytestmark = pytest.mark.server

PASSAGE = (
    "계월은 어려서 부모를 잃고 여공의 집에서 보국과 함께 자랐다. 계월은 남자 옷을 입고 보국과 함께 과거에 "
    "나아가 장원으로 급제하였다. 그 뒤 계월은 대원수가 되어 서달의 난을 평정하였다."
)
TAUGHT = (
    ("계월은 누구와 함께 자랐는가?", "계월은 여공의 집에서 보국과 함께 자랐다."),
    ("계월은 과거에서 어떤 성적을 거두었는가?", "계월은 장원으로 급제하였다."),
    ("계월은 대원수가 되어 무엇을 하였는가?", "계월은 서달의 난을 평정하였다."),
    ("계월은 어려서 누구를 잃었는가?", "계월은 어려서 부모를 잃었다."),
)
ASKED = "계월은 어떤 옷차림으로 과거에 나아갔는가?"


def user(question: str) -> str:
    return f"Passage:\n\n{PASSAGE}\n\nQuestion: {question}"


def test_a_tuned_student_answers_and_prefers_the_passages_answer(tmp_path: Path) -> None:
    configured = ProxyConfig()
    config = configured.model_copy(
        update={
            "model": os.environ.get("C2M_TEST_STUDENT_MODEL", configured.model),
            "iters": 4,
            "batch_size": 2,
            "num_layers": 4,
            "max_seq_length": 1024,
        }
    )
    student = MlxStudent()
    snapshot = student.snapshot(config.model, config.revision)
    rows = [
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user(question)},
            {"role": "assistant", "content": answer},
        ]
        for question, answer in TAUGHT
    ]
    asked = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{user(ASKED)}\n\n{RL_INSTRUCTION}"},
    ]
    adapters, log = tmp_path / "adapters", tmp_path / "train.log"
    with student.tune(snapshot, rows, adapters=adapters, config=config, log=log) as (tuned, training):
        reply = tuned.reply(asked, 32)
        right, wrong = tuned.loglik(asked, "남자 옷"), tuned.loglik(asked, "여자 옷")
    assert (adapters / ADAPTERS).stat().st_size > 0
    assert training.loss is not None
    assert training.tokens > 0
    assert reply.strip(), log.read_text()
    assert "<|channel>" not in reply, "the student thinks aloud: its template's thinking is on"
    assert right > wrong, (reply, right, wrong)
