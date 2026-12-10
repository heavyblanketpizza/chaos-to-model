from chaos_to_model.config import ExportProfile, WorkspaceConfig
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.synthesis.contexts import ContextStage
from chaos_to_model.synthesis.questions import QuestionsStage, Writer
from chaos_to_model.synthesis.synthesize import SynthesizeStage


def _sources(config: WorkspaceConfig) -> tuple[dict[str, ExportProfile], dict[str, ExportProfile]]:
    try:
        read = {recipe.source: config.source_profile(name) for name, recipe in config.recipes.items()}
    except ValueError as error:
        raise ConfigError(str(error)) from None
    asked = {name: profile for name, profile in config.exports.items() if profile.questions is not None}
    return read, dict(sorted({**read, **asked}.items()))


def build_synthesis_stages(config: WorkspaceConfig) -> tuple[ContextStage, SynthesizeStage]:
    read, cut = _sources(config)
    return (
        ContextStage(config.synthesis, cut),
        SynthesizeStage(
            config.generator,
            config.recipes,
            read,
            language=config.language,
            pii=config.pii,
            spans=config.spans,
            roles=config.generator_roles,
            control_works=config.control_works,
        ),
    )


def build_questions_stages(config: WorkspaceConfig) -> tuple[ContextStage, QuestionsStage]:
    _, cut = _sources(config)
    writers = [
        Writer(
            profile=name,
            recipe=questions.recipe(name),
            model=config.question_writer(name),
            splits=frozenset(questions.splits),
            control_work=profile.control_work,
        )
        for name, profile in config.exports.items()
        if (questions := profile.questions) is not None
    ]
    return (
        ContextStage(config.synthesis, cut),
        QuestionsStage(
            writers,
            {writer.profile: config.exports[writer.profile] for writer in writers},
            language=config.language,
            pii=config.pii,
            spans=config.spans,
            control_works=config.control_works,
        ),
    )
