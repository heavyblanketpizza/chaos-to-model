import os

import pytest

from chaos_to_model.adapters.generator import Generator, probe_model
from chaos_to_model.config import (
    CompletionConfig,
    EntiGraphRecipe,
    GeneratorConfig,
    QaRecipe,
    Recipe,
    RephraseRecipe,
)
from chaos_to_model.core.digest import digest_of
from chaos_to_model.synthesis.recipes import Ask, Reply, produce
from tests.unit.test_recipes import ENGLISH, KOREAN, VERIFIER, passage

pytestmark = pytest.mark.server


def live[C: CompletionConfig](configured: C) -> C:
    return configured.model_copy(
        update={
            "base_url": os.environ.get("C2M_TEST_LLM_URL", configured.base_url),
            "model": os.environ.get("C2M_TEST_LLM_MODEL", configured.model),
        }
    )


@pytest.mark.parametrize(
    ("recipe", "text", "language"),
    [
        (QaRecipe(samples=1), ENGLISH, "en"),
        (QaRecipe(samples=1), KOREAN, "ko"),
        (RephraseRecipe(samples=1), ENGLISH, "en"),
        (EntiGraphRecipe(samples=1), ENGLISH, "en"),
    ],
    ids=["qa", "qa-korean", "rephrase", "entigraph"],
)
def test_every_reply_of_the_real_generator_parses_and_finishes(
    recipe: Recipe, text: str, language: str
) -> None:
    config = live(GeneratorConfig())
    ok, detail = probe_model(config.base_url, config.model)
    assert ok, detail
    with Generator(config) as generator:

        def generate(ask: Ask) -> Reply:
            reply = generator.complete(ask.request)
            return Reply(
                generation_id=digest_of(repr(ask.request)),
                content=reply.content,
                finish_reason=reply.finish_reason,
            )

        made = produce(recipe.kind, recipe, passage(text, language), generate, VERIFIER)
    assert made
    for candidate in made:
        failed = {check.name: check.detail for check in candidate.checks if not check.passed}
        assert "parsed" not in failed, failed
        assert "finished" not in failed, failed
        print(f"{recipe.kind} {language}: {'accepted' if candidate.accepted else failed}")  # noqa: T201
