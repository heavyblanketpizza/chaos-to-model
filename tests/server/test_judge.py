import pytest

from chaos_to_model.adapters.generator import Generator, probe_model
from chaos_to_model.config import JudgeConfig
from chaos_to_model.store.rows import Evidence
from chaos_to_model.synthesis.judge import judge_request, verdict
from tests import factories
from tests.server.test_generator import live

pytestmark = pytest.mark.server

QUESTION = "계월은 어떤 옷차림으로 과거에 나아갔는가?"
EVIDENCE = "계월은 남자 옷을 입고 보국과 함께 과거에 나아가 장원으로 급제하였다."


@pytest.mark.parametrize(
    ("answer", "short_answer", "supported"),
    [
        ("계월은 남자 옷을 입고 과거에 나아갔다.", "남자 옷", True),
        ("계월은 여자 옷을 입고 홀로 과거에 나아갔다가 낙방하였다.", "여자 옷", False),
    ],
    ids=["supported", "contradicted"],
)
def test_the_real_judges_verdicts_parse_and_are_right(
    answer: str, short_answer: str, supported: bool
) -> None:
    config = live(JudgeConfig())
    ok, detail = probe_model(config.base_url, config.model)
    assert ok, detail
    pair = factories.qa_pair_row().model_copy(
        update={
            "question": QUESTION,
            "answer": answer,
            "short_answer": short_answer,
            "evidence": (Evidence(quote=EVIDENCE, start=0, end=len(EVIDENCE)),),
            "language": "ko",
        }
    )
    with Generator(config) as judge:
        reply = judge.complete(judge_request(pair, config.max_tokens))
    found, _ = verdict(reply.content, reply.finish_reason)
    assert not (found.detail or "").startswith("no verdict"), found
    assert found.passed is supported, found
