import re
import sys
from pathlib import Path

import pytest
from scripts import serve_model

from chaos_to_model.config import (
    DescriberConfig,
    ExportProfile,
    FiguresConfig,
    GeneratorConfig,
    QaRecipe,
    ReaderConfig,
    SandboxConfig,
    SpansConfig,
    WorkspaceConfig,
    default_config_toml,
    load_config,
    platform_config_toml,
)
from chaos_to_model.core.curation import SensitivityLevel
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.proxy import family_warning

_GEMMA = "google/gemma-4-26B-A4B-it"
_QWEN = "Qwen/Qwen4-35B-A3B-FP8"
_QA_ONLY = '[exports.research]\nrecipes = ["qa"]\n'
_RESEARCH = '[exports.research]\nrights = ["public-domain", "open-license", "licensed", "unknown"]\n'
_ROLES = f'[generators.bulk]\nmodel = "Qwen/Qwen3-4B"\n[generators.deep]\nmodel = "{_GEMMA}"\n'
_SOLO = '[readers.solo]\nbase_url = "http://x/v1"\nmodel = "m"\nprompt = "p"\nlicense = "MIT"\n'
_MARKER = (
    '[escalate]\npreference = ["marker", "base"]\n'
    '[readers.marker]\nbase_url = "http://x/v1"\nmodel = "m"\nprompt = "p"\nlicense = "OpenRAIL-M"\n'
)
_SAME_FAMILY = f'[generator]\nmodel = "Qwen/Qwen3-4B"\n[judge]\nmodel = "{_QWEN}"\n'
_WRITER = "[exports.research.questions.writer]\n"
_CONTROLLED = '[exports.control]\ncontrol_work = "w1"\nrecipes = []\n[exports.control.questions]\n'
_REFUSED = {
    "unknown key": ("[screen]\nsample_rat = 0.5\n", r"screen\.sample_rat"),
    "out of range": ("[escalate]\nagree_threshold = 1.5\n", r"escalate\.agree_threshold"),
    "invalid toml": ("[screen\n", "not valid TOML"),
    "disallowed reader license": (_MARKER, "OpenRAIL-M"),
    "preference names must exist": ('[escalate]\npreference = ["mystery", "base"]\n', "mystery"),
    "preference needs a reader": ('[escalate]\npreference = ["base"]\n', "at least one reader"),
    "preference must be unique": ('[escalate]\npreference = ["paddleocr-vl", "paddleocr-vl"]\n', "unique"),
    "readers table replaces defaults": (_SOLO, "not in \\[readers\\]"),
    "splits sum to one": ("[cluster]\nsplits = { train = 0.9, test = 0.2 }\n", r"cluster\.splits.*sum to 1"),
    "split names": ('[cluster]\nsplits = { "Train Set" = 1.0 }\n', r"cluster\.splits.*'Train Set'"),
    "chunk sizes": ("[compose]\nchunk_chars = 5000\nmax_chunk_chars = 4000\n", r"compose.*max_chunk_chars"),
    "profile rejects unknown kind": ('[exports.public]\nredact = ["names"]\n', r"exports\.public\.redact"),
    "tokenizer": ('[exports.public]\ntokenizer = "llama3"\n', r"exports\.public\.tokenizer.*'o200k_base'"),
    "shard bytes lower bound": (
        "[exports.public]\nshard_bytes = 1_000_000\n",
        r"exports\.public\.shard_bytes.*greater than or equal to 67108864",
    ),
    "a recipe without kind": ('[recipes.mine]\nsource = "research"\n', r"recipes\.mine"),
    "a listed recipe reading an unknown profile": (
        f'[recipes.qa]\nkind = "qa"\nsource = "nowhere"\n{_QA_ONLY}',
        r"recipe 'qa' reads profile 'nowhere'",
    ),
    "a profile listing an unknown recipe": (
        '[exports.public]\nrecipes = ["nope"]\n',
        r"profile 'public' lists recipes not in \[recipes\]: \['nope'\]",
    ),
    "a listed recipe must read the same view": (
        (
            '[recipes.qa]\nkind = "qa"\nsource = "lax"\n[exports.lax]\nredact = ["email"]\n'
            '[exports.strict]\nrecipes = ["qa"]\n'
        ),
        r"profile 'strict' lists recipe 'qa', which reads profile 'lax'.*redact",
    ),
    "generator license": ('[generator]\nlicense = "Llama-3.1"\n', r"generator.*'Llama-3.1'"),
    "judge license": ('[judge]\nlicense = "Llama-3.1"\n', r"judge.*'Llama-3.1'"),
    "recipe names cannot hold a colon": ('[recipes."a:b"]\nkind = "qa"\n', "recipes"),
    "min context chars": ("[synthesis]\ncontext_chars = 300\n", r"synthesis.*min_context_chars"),
    "figures reader exists": (
        '[figures]\nenabled = true\nreader = "nope"\n',
        r"figures\.reader.*'nope'.*not in \[readers\]",
    ),
    "figures reader is layout": (
        '[figures]\nenabled = true\nreader = "glm-ocr"\n',
        r"figures\.reader.*'glm-ocr'.*layout",
    ),
    "the figures reader license must be allowed": (
        (
            '[figures]\nenabled = true\nreader = "custom"\n'
            '[readers.paddleocr-vl]\nkind = "layout"\nbase_url = "http://x/v1"\nmodel = "p"\n'
            'license = "Apache-2.0"\n'
            '[readers.glm-ocr]\nbase_url = "http://x/v1"\nmodel = "g"\nprompt = "p"\nlicense = "MIT"\n'
            '[readers.custom]\nkind = "layout"\nbase_url = "http://x/v1"\n'
            'model = "m"\nlicense = "OpenRAIL-M"\n'
        ),
        r"custom.*'OpenRAIL-M'",
    ),
    "describer license": ('[figures.describer]\nlicense = "GPL-3.0"\n', r"describer.*'GPL-3.0'"),
    "generator role license": ('[generators.bulk]\nlicense = "Llama-3.1"\n', r"bulk generator.*'Llama-3.1'"),
    "a second writer asks of defined splits": (
        f'{_RESEARCH}[exports.research.questions]\nsplits = ["heldout"]\n',
        r"splits \['heldout'\]",
    ),
    "a second writer under a disallowed license": (
        f'{_RESEARCH}{_WRITER}model = "mistralai/Ministral-3-8B"\nlicense = "Llama-3.1"\n',
        r"question writer has license 'Llama-3.1'",
    ),
    "no recipe reads a control profile": (
        f'{_CONTROLLED}[recipes.qa]\nsource = "control"\n',
        r"recipe 'qa' reads control profile 'control'",
    ),
    "a control work has one profile": (
        f'{_CONTROLLED}[exports.second]\ncontrol_work = "w1"\n[exports.second.questions]\n',
        r"name the same control work",
    ),
}


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c2m.toml"
    path.write_text(text)
    return path


def _load(tmp_path: Path, text: str) -> WorkspaceConfig:
    return load_config(_write(tmp_path, text))


@pytest.mark.parametrize(("text", "match"), _REFUSED.values(), ids=_REFUSED.keys())
def test_a_configuration_breaking_a_rule_is_refused(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        _load(tmp_path, text)


def test_defaults_that_are_decisions() -> None:
    config = WorkspaceConfig()
    assert config.describe.web.sensitivity == (SensitivityLevel.PUBLIC,)
    public, research = config.exports["public"], config.exports["research"]
    assert (public.rights, public.sensitivity) == (("public-domain", "open-license"), ("public",))
    assert research.rights == ("public-domain", "open-license", "licensed", "unknown")
    assert research.sensitivity == ("public", "personal")
    assert config.generator.model != config.judge.model, "a judge of the generator's family flatters it"
    assert config.describe.model == config.generator.model
    assert config.figures.enabled is False
    assert FiguresConfig().enabled is False
    assert "oMLX" not in default_config_toml()
    assert "calibrated in D3" not in default_config_toml()
    assert "<checkout>" not in default_config_toml()


def test_sandbox_can_be_disabled_and_its_deadline_must_be_positive(tmp_path: Path) -> None:
    assert _load(tmp_path, "[sandbox]\nenabled = false\n").sandbox.enabled is False
    with pytest.raises(ConfigError, match=r"sandbox\.unit_timeout_s"):
        _load(tmp_path, "[sandbox]\nunit_timeout_s = 0\n")


@pytest.mark.parametrize(
    "text",
    [default_config_toml(), "", "[ingest]\nfollow_symlinks = false\n"],
    ids=["defaults round trip", "empty file", "a phase 1 file without the later sections"],
)
def test_the_defaults_and_files_that_leave_them_out_load_as_the_defaults(tmp_path: Path, text: str) -> None:
    assert _load(tmp_path, text) == WorkspaceConfig()


def test_files_from_older_defaults_still_load(tmp_path: Path) -> None:
    draft = '[metadata_agent]\nbase_url = "http://127.0.0.1:8083/v1"\n'
    assert _load(tmp_path, draft) == WorkspaceConfig()
    before_synthesis = '[exports.research]\nrights = ["unknown"]\n'
    research = _load(tmp_path, before_synthesis).exports["research"]
    assert research.recipes == ("qa", "spa", "focal", "dialogue", "bridge", "solve", "entigraph")
    tuned = _load(tmp_path, before_synthesis + "[recipes.qa]\nshare = 0.1\n")
    assert tuned.exports["research"].recipes == ("qa",)


def test_missing_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no configuration"):
        load_config(tmp_path / "absent.toml")


def test_policy_can_allow_a_license(tmp_path: Path) -> None:
    text = f'[policy]\nallowed_model_licenses = ["Apache-2.0", "MIT", "OpenRAIL-M"]\n{_MARKER}'
    assert _load(tmp_path, text).readers["marker"].license == "OpenRAIL-M"


def test_readers_in_preference_order() -> None:
    assert WorkspaceConfig().escalate.readers == ("paddleocr-vl", "glm-ocr")


def test_section_digest_isolated() -> None:
    base = WorkspaceConfig()
    changed = base.model_copy(update={"escalate": base.escalate.model_copy(update={"agree_threshold": 0.7})})
    assert digest_of(base.parse) == digest_of(changed.parse)
    assert digest_of(base.escalate) != digest_of(changed.escalate)


def test_reader_chat_url() -> None:
    reader = ReaderConfig(base_url="http://127.0.0.1:8000/v1/", model="m", prompt="OCR:", license="MIT")
    assert reader.chat_completions_url == "http://127.0.0.1:8000/v1/chat/completions"


def test_a_profile_inherits_unset_keys_from_the_defaults(tmp_path: Path) -> None:
    config = _load(tmp_path, '[exports.mine]\nrights = ["unknown"]\n')
    assert set(config.exports) == {"mine"}
    assert config.exports["mine"].rights == ("unknown",)
    assert config.exports["mine"].drop_sections == ("front", "toc", "index")
    assert config.recipes["qa"].source == "research", "an unlisted recipe may name a missing profile"


def test_export_profile_names_are_safe_directory_names(tmp_path: Path) -> None:
    for name in ("../escape", "a/b", "Has Space", ""):
        with pytest.raises(ConfigError, match="exports"):
            _load(tmp_path, f'[exports."{name}"]\nrights = ["unknown"]\n')
    assert set(_load(tmp_path, '[exports.public-2026_v2]\nrights = ["unknown"]\n').exports) == {
        "public-2026_v2"
    }


def test_a_retired_status_beside_unknown_drops_out_and_alone_says_what_to_change(tmp_path: Path) -> None:
    research = _load(tmp_path, '[exports.research]\nrights = ["purchased-copy", "unknown"]\n')
    assert research.exports["research"].rights == ("unknown",)
    with pytest.raises(
        ConfigError,
        match=r"exports\.research\.rights\.0: 'purchased-copy'.*'purchase'; use 'unknown' instead",
    ) as error:
        _load(tmp_path, '[exports.research]\nrights = ["purchased-copy"]\n')
    assert "--" not in str(error.value)


def test_admission_and_file_options_may_differ_from_a_recipes_source(tmp_path: Path) -> None:
    text = (
        '[recipes.qa]\nkind = "qa"\nsource = "wide"\n'
        '[exports.wide]\nrights = ["unknown"]\nsign = false\n'
        '[exports.narrow]\nrecipes = ["qa"]\ntrainer = "mlx"\nunit = "section"\n'
    )
    assert _load(tmp_path, text).exports["narrow"].recipes == ("qa",)


def test_the_span_checker_is_off_by_default_and_held_to_the_license_policy(tmp_path: Path) -> None:
    spans = WorkspaceConfig().spans
    assert (spans.enabled, spans.second_opinion) == (False, None)
    assert "ko" not in spans.languages, "the checker was not trained on Korean"
    opinion = _load(tmp_path, "[spans.second_opinion]\n").spans.second_opinion
    assert opinion is not None
    assert (opinion.license, opinion.languages) == ("Apache-2.0", ("en",))
    assert len(opinion.revision) == 40, "HHEM runs its repository's code, so a snapshot is pinned"
    with pytest.raises(ConfigError, match=r"span checker's second opinion.*'CC-BY-NC-4.0'"):
        _load(tmp_path, '[spans.second_opinion]\nlicense = "CC-BY-NC-4.0"\n')
    with pytest.raises(ConfigError, match=r"span checker has license 'Llama-3.1'"):
        _load(tmp_path, '[spans]\nlicense = "Llama-3.1"\n')
    with pytest.raises(ConfigError, match=r"spans\.languages"):
        _load(tmp_path, '[spans]\nlanguages = ["ko"]\n')


def test_a_judges_position_bias_line_is_a_distance_from_one_half(tmp_path: Path) -> None:
    assert WorkspaceConfig().judge.gate.max_position_bias == 0.1
    config = _load(tmp_path, "[judge]\nmax_position_bias = 0.5\n")
    assert config.judge.gate.max_position_bias == 0.5
    with pytest.raises(ConfigError, match=r"judge\.max_position_bias"):
        _load(tmp_path, "[judge]\nmax_position_bias = 0.6\n")


def test_generator_identity_excludes_url_timeout_and_concurrency() -> None:
    here = GeneratorConfig()
    there = GeneratorConfig(base_url="http://elsewhere/v1", timeout_s=5.0, concurrency=1)
    assert here.identity == there.identity
    assert here.extra == {"chat_template_kwargs": {"enable_thinking": False}}
    assert here.identity != GeneratorConfig(extra={}).identity
    assert here.label == "mlx-community/gemma-4-26B-A4B-it-qat-4bit@unpinned"
    assert GeneratorConfig(revision="abc123").label == "mlx-community/gemma-4-26B-A4B-it-qat-4bit@abc123"


def test_figures_off_need_no_reader(tmp_path: Path) -> None:
    text = '[figures]\nenabled = false\nreader = "nope"\n'
    assert _load(tmp_path, text).figures.enabled is False


def test_a_configuration_from_before_figures_keeps_them_off(tmp_path: Path) -> None:
    tables = r"^\[figures[].].*?(?=^\[(?!figures[].]))"
    before = re.sub(tables, "", default_config_toml(), flags=re.DOTALL | re.MULTILINE)
    assert "[figures" not in before
    assert _load(tmp_path, before).figures == FiguresConfig(enabled=False)
    assert _load(tmp_path, before + "[figures]\nenabled = true\n").figures == FiguresConfig(enabled=True)


def test_a_configuration_from_before_figures_loads_without_a_reader(tmp_path: Path) -> None:
    on = "[figures]\nenabled = true\n"
    solo = f'[escalate]\npreference = ["solo", "base"]\n{_SOLO}'
    assert _load(tmp_path, solo + on).figures.reader == ""
    page_paddle = (
        '[readers.paddleocr-vl]\nbase_url = "http://x/v1"\nmodel = "p"\nprompt = "OCR:"\n'
        'license = "Apache-2.0"\n'
        '[readers.glm-ocr]\nbase_url = "http://x/v1"\nmodel = "g"\nprompt = "p"\nlicense = "MIT"\n'
    )
    assert _load(tmp_path, page_paddle + on).figures.reader == ""


def test_the_describer_identity_excludes_url_timeout_and_concurrency() -> None:
    here = DescriberConfig()
    there = DescriberConfig(base_url="http://elsewhere/v1", timeout_s=5.0, concurrency=4)
    assert here.identity == there.identity
    assert here.identity != DescriberConfig(revision="abc123").identity
    assert here.label == "mlx-community/Qwen4-35B-A3B-4bit@unpinned"
    assert here.extra["enable_thinking"] is False


def test_generator_extras_load_from_toml(tmp_path: Path) -> None:
    text = "[generator]\nextra = { chat_template_kwargs = { enable_thinking = false }, top_p = 0.9 }\n"
    config = _load(tmp_path, text)
    assert config.generator.extra == {"chat_template_kwargs": {"enable_thinking": False}, "top_p": 0.9}


def test_the_order_of_a_views_lists_does_not_matter(tmp_path: Path) -> None:
    text = (
        '[recipes.qa]\nkind = "qa"\nsource = "one"\n'
        '[exports.one]\nredact = ["email", "phone"]\ndrop_sections = ["toc", "front"]\n'
        '[exports.two]\nredact = ["phone", "email"]\ndrop_sections = ["front", "toc"]\nrecipes = ["qa"]\n'
    )
    config = _load(tmp_path, text)
    assert config.exports["one"].view == config.exports["two"].view


def test_a_recipe_named_for_its_kind_needs_no_kind(tmp_path: Path) -> None:
    recipe = _load(tmp_path, f"[recipes.qa]\nshare = 0.2\n{_QA_ONLY}").recipes["qa"]
    assert isinstance(recipe, QaRecipe)
    assert recipe.share == 0.2


def test_a_file_with_recipes_and_no_exports_exports_the_recipes_that_read_each_profile(
    tmp_path: Path,
) -> None:
    config = _load(tmp_path, "[recipes.qa]\n[recipes.rephrase]\n[recipes.entigraph]\n")
    assert config.exports["research"].recipes == ("qa", "rephrase", "entigraph")
    assert config.exports["research"].rights == WorkspaceConfig().exports["research"].rights
    assert config.exports["public"] == WorkspaceConfig().exports["public"]
    assert config.exports["quick"] == config.exports["research"].model_copy(update={"judge": False})


def test_a_question_writer_table_with_no_serve_command_hashes_as_before_serve_existed(tmp_path: Path) -> None:
    research = '[exports.research]\nrights = ["public-domain", "open-license", "licensed", "unknown"]\n'
    writer = (
        "[exports.research.questions.writer]\n"
        'base_url = "http://127.0.0.1:8081/v1"\n'
        'model = "mlx-community/Qwen3.8-27B-4bit"\n'
        'license = "Apache-2.0"\n'
    )
    profile = _load(tmp_path, research + writer).exports["research"]
    assert digest_of(profile) == "54855e4a95d74399600c3c5cb61aa867705a428307a11dbdb3de88176126c829"
    served = _load(tmp_path, research + writer + 'serve = ["mlx_lm.server"]\n').exports["research"]
    assert served.model_dump(mode="json")["questions"]["writer"]["serve"] == ["mlx_lm.server"]


def test_recipes_no_profile_lists_are_named(tmp_path: Path) -> None:
    assert WorkspaceConfig().unlisted_recipes == ()
    none = _load(tmp_path, "[exports.research]\nrecipes = []\n")
    assert none.unlisted_recipes == ("bridge", "dialogue", "entigraph", "focal", "qa", "solve", "spa")


@pytest.mark.darwin
def test_auto_device_is_the_apple_gpu_so_mac_parses_keep_their_keys(tmp_path: Path) -> None:
    assert WorkspaceConfig().parse.device == "mps"
    assert _load(tmp_path, '[parse]\ndevice = "auto"\n').parse.device == "mps"
    assert digest_of(WorkspaceConfig().parse) == digest_of(_load(tmp_path, "").parse)
    assert _load(tmp_path, '[parse]\ndevice = "cpu"\n').parse.device == "cpu"


@pytest.mark.linux
def test_a_mac_workspaces_device_works_unedited_on_linux(tmp_path: Path) -> None:
    assert _load(tmp_path, '[parse]\ndevice = "mps"\n').parse.device == "auto"
    assert WorkspaceConfig().parse.device == "auto"
    assert _load(tmp_path, '[parse]\ndevice = "cuda"\n').parse.device == "cuda"


def test_the_linux_overlay_is_merged_over_the_workspace_file_on_linux_only(tmp_path: Path) -> None:
    path = _write(
        tmp_path, '[screen]\nsample_rate = 0.5\ndpi = 150\n[generator]\nmodel = "mlx-community/Q-4bit"\n'
    )
    (tmp_path / "c2m.linux.toml").write_text('[screen]\ndpi = 300\n[generator]\nmodel = "Qwen/Q"\n')
    on_linux, on_mac = load_config(path, platform="linux"), load_config(path, platform="darwin")
    assert (on_linux.screen.sample_rate, on_linux.screen.dpi, on_linux.generator.model) == (
        0.5,
        300,
        "Qwen/Q",
    )
    assert on_linux.generator.base_url == WorkspaceConfig().generator.base_url
    assert (on_mac.screen.dpi, on_mac.generator.model) == (150, "mlx-community/Q-4bit")


def test_a_bad_overlay_is_named_in_the_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "")
    (tmp_path / "c2m.linux.toml").write_text("[screen]\ndpi = -1\n")
    with pytest.raises(ConfigError, match=r"c2m\.toml with c2m\.linux\.toml: screen\.dpi"):
        load_config(path, platform="linux")
    (tmp_path / "c2m.linux.toml").write_text("[screen\n")
    with pytest.raises(ConfigError, match=r"c2m\.linux\.toml is not valid TOML"):
        load_config(path, platform="linux")


@pytest.mark.linux
def test_a_sandbox_this_system_lacks_is_refused_with_the_way_out() -> None:
    from chaos_to_model.pipeline.sandbox import Sandbox  # noqa: PLC0415

    assert not Sandbox(SandboxConfig(), (), ()).config.enabled
    with pytest.raises(ConfigError, match=r"--no-sandbox.*enabled = false"):
        Sandbox(SandboxConfig(enabled=True), (), ())
    assert not Sandbox(SandboxConfig(enabled=False), (), ()).config.enabled


def test_an_unset_generator_role_is_the_generator(tmp_path: Path) -> None:
    config = _load(tmp_path, f'[generator]\nmodel = "{_GEMMA}"\n')
    assert config.generators.bulk is None
    assert config.generators.deep is None
    assert config.generator_for("bulk") == config.generator == config.generator_for("deep")


def test_a_generator_role_names_its_own_model(tmp_path: Path) -> None:
    text = f'[generators.bulk]\nmodel = "mistralai/Ministral-3-3B"\n[generators.deep]\nmodel = "{_GEMMA}"\n'
    config = _load(tmp_path, text)
    assert config.generator_for("bulk").model == "mistralai/Ministral-3-3B"
    assert config.generator_for("deep").model == _GEMMA
    assert config.generator_for("deep").base_url == WorkspaceConfig().generator.base_url


def test_a_generator_role_without_model_inherits_generator_model(tmp_path: Path) -> None:
    text = (
        f'[generator]\nmodel = "{_QWEN}"\n'
        f'[judge]\nmodel = "{_GEMMA}"\n'
        '[generators.deep]\nbase_url = "http://127.0.0.1:9/v1"\n'
    )
    config = _load(tmp_path, text)
    assert config.generator_for("deep").model == _QWEN
    assert config.generator_for("deep").base_url == "http://127.0.0.1:9/v1"


def test_a_recipe_names_a_generator_role(tmp_path: Path) -> None:
    config = WorkspaceConfig()
    deep = {name for name, recipe in config.recipes.items() if recipe.generator == "deep"}
    assert deep == {"dialogue", "bridge", "solve"}, "dialogues, bridges and worked solutions (§4.4)"
    deep = _load(tmp_path, f'[recipes.qa]\ngenerator = "deep"\n{_QA_ONLY}')
    assert deep.recipes["qa"].generator == "deep"
    with pytest.raises(ConfigError, match=r"recipes\.qa\..*generator.*bulk.*deep"):
        _load(tmp_path, f'[recipes.qa]\ngenerator = "huge"\n{_QA_ONLY}')


def test_a_judge_may_share_the_bulk_generators_family(tmp_path: Path) -> None:
    config = _load(tmp_path, f'{_ROLES}[judge]\nmodel = "{_QWEN}"\n')
    assert config.generator_for("bulk").model_family == config.judge.model_family == "qwen"
    config.validate_judge_family()


def test_judge_family_check_is_lazy_so_small_models_load_for_quick_and_fail_only_when_judged(
    tmp_path: Path,
) -> None:
    recipes = (
        "[recipes.qa]\n[recipes.rephrase]\n[recipes.entigraph]\n"
        '[exports.research]\nrecipes = ["qa", "rephrase", "entigraph"]\n'
    )
    bulk_only = _load(tmp_path, _SAME_FAMILY + recipes)
    assert bulk_only.generator.model_family == bulk_only.judge.model_family
    bulk_only.validate_judge_family()

    small_qwen = _load(tmp_path, '[generator]\nmodel = "mlx-community/Qwen3-4B-Instruct-2507-4bit"\n')
    assert small_qwen.generator.model_family == small_qwen.judge.model_family == "qwen"
    with pytest.raises(ConfigError, match=r"judge .*qwen.*deep generator"):
        small_qwen.validate_judge_family()

    deep_role = _load(tmp_path, f'[generators.deep]\nmodel = "Qwen/Qwen3-4B"\n[judge]\nmodel = "{_QWEN}"\n')
    with pytest.raises(ConfigError, match=r"judge .*qwen.*deep generator"):
        deep_role.validate_judge_family()

    deep_recipe = _load(tmp_path, f'{_SAME_FAMILY}[recipes.qa]\ngenerator = "deep"\n{_QA_ONLY}')
    with pytest.raises(ConfigError, match=r"judge .*qwen.*deep generator"):
        deep_recipe.validate_judge_family()


def test_t1_recipes_load_by_their_names(tmp_path: Path) -> None:
    recipes = "[recipes.spa]\n[recipes.focal]\n[recipes.dialogue]\n"
    config = _load(tmp_path, f'{recipes}[exports.research]\nrecipes = ["spa", "focal", "dialogue"]\n')
    spa, focal, dialogue = (config.recipes[name] for name in ("spa", "focal", "dialogue"))
    assert (spa.kind, spa.samples, spa.generator) == ("spa", 7, "bulk")
    assert (focal.kind, focal.generator) == ("focal", "bulk")
    assert (dialogue.kind, dialogue.samples, dialogue.generator) == ("dialogue", 2, "deep")
    with pytest.raises(ConfigError, match=r"samples.*n_questions"):
        _load(tmp_path, '[recipes.focal]\nsamples = 7\n[exports.research]\nrecipes = ["focal"]\n')


def test_phase_5_changes_three_defaults_on_purpose(tmp_path: Path) -> None:
    config = WorkspaceConfig()
    t1 = ("qa", "spa", "focal", "dialogue", "bridge", "solve", "entigraph")
    assert tuple(config.recipes) == t1
    assert config.exports["research"].recipes == t1
    assert all(recipe.share == 1.0 for recipe in config.recipes.values())
    qa = config.recipes["qa"]
    assert isinstance(qa, QaRecipe)
    assert (qa.samples, len(qa.kinds), qa.rationale) == (8, 6, False)
    assert not config.exports["research"].sft_abstain
    assert config.exports["research"].rationale == "none"
    rephrase = _load(tmp_path, '[recipes.rephrase]\n[exports.research]\nrecipes = ["rephrase"]\n')
    assert rephrase.recipes["rephrase"].kind == "rephrase", "still loadable"


def test_no_profile_has_a_second_writer_or_a_control_work_unless_it_names_one() -> None:
    config = WorkspaceConfig()
    assert all(profile.questions is None for profile in config.exports.values())
    assert config.control_works == {}


def test_a_second_writer_is_the_judges_model_by_default_and_asks_of_held_out_works(tmp_path: Path) -> None:
    config = _load(tmp_path, f"{_RESEARCH}[exports.research.questions]\n")
    questions = config.exports["research"].questions
    assert questions is not None
    assert questions.splits == ("validation", "test")
    writer = config.question_writer("research")
    assert (writer.base_url, writer.model, writer.revision) == (
        config.judge.base_url,
        config.judge.model,
        config.judge.revision,
    )
    recipe = questions.recipe("research")
    assert (recipe.source, recipe.share, recipe.samples, recipe.rationale) == ("research", 1.0, 8, False)


def test_a_second_writer_may_be_a_model_of_its_own(tmp_path: Path) -> None:
    table = f'{_WRITER}model = "mistralai/Ministral-3-8B"\nbase_url = "http://x/v1"\n'
    config = _load(tmp_path, f"{_RESEARCH}{table}")
    assert config.question_writer("research").model == "mistralai/Ministral-3-8B"


def test_a_second_writer_of_a_generators_family_is_refused(tmp_path: Path) -> None:
    gemma = f'{_WRITER}model = "{_GEMMA}"\n'
    with pytest.raises(ConfigError, match=r"question writer .*gemma.* another family"):
        _load(tmp_path, f"{_RESEARCH}{gemma}")
    roles = f'{_ROLES}[judge]\nmodel = "mistralai/Ministral-3-8B"\n'
    qwen = f'{_WRITER}model = "Qwen/Qwen3-8B"\n'
    with pytest.raises(ConfigError, match=r"question writer .*qwen"):
        _load(tmp_path, f"{roles}{_RESEARCH}{qwen}")
    config = _load(tmp_path, f"{roles}{_RESEARCH}[exports.research.questions]\n")
    assert config.question_writer("research").model_family == "mistral", "the judge, of neither family"


def test_a_control_profile_needs_its_writer_and_lists_no_recipe(tmp_path: Path) -> None:
    control = '[exports.control]\ncontrol_work = "w1"\n'
    with pytest.raises(ConfigError, match=r"give it a questions table"):
        _load(tmp_path, control)
    with pytest.raises(ConfigError, match=r"synthesizes nothing from its work"):
        _load(tmp_path, f'{control}recipes = ["qa"]\n[exports.control.questions]\n')
    config = _load(tmp_path, f"{control}[exports.control.questions]\n")
    assert config.control_works == {"w1": "control"}
    assert config.exports["control"].recipes == ()


def test_the_generator_and_the_judge_take_a_serve_command_that_is_not_their_identity(tmp_path: Path) -> None:
    text = (
        '[generator]\nserve = ["mlx_lm.server", "--port", "8080"]\nserve_timeout_s = 60.0\n'
        '[judge]\nserve = ["judge.sh"]\n[exports.research.questions]\n'
    )
    config = _load(tmp_path, text)
    assert (config.generator.serve, config.generator.serve_timeout_s) == (
        ("mlx_lm.server", "--port", "8080"),
        60.0,
    )
    assert config.question_writer("research").serve == ("judge.sh",), "the judge writes as it judges"
    assert config.generator.identity == GeneratorConfig().identity


def test_a_profile_applies_the_judge_unless_it_says_not_to_and_hashes_as_before_when_it_does() -> None:
    assert "judge" not in ExportProfile().model_dump()
    assert (
        digest_of(ExportProfile())
        == digest_of(ExportProfile(judge=True))
        != digest_of(ExportProfile(judge=False))
    )
    assert ExportProfile.model_validate(ExportProfile(judge=False).model_dump()).judge is False
    exports = WorkspaceConfig().exports
    assert exports["quick"] == exports["research"].model_copy(update={"judge": False})


def test_default_config_toml_documents_multimodal_options() -> None:
    text = default_config_toml()
    for token in (
        "context_images = 8",
        "[recipes.interleaved_qa]",
        "[recipes.cross_modal_bridge]",
        "[recipes.visual_solve]",
        "[recipes.figure_to_code]",
        "[recipes.visual_ground]",
        "[recipes.contrastive_abstain]",
        "visual_necessary",
        "prose_necessary",
        "difficulty_band",
        "mlx-vlm",
        "verl",
        "openai",
    ):
        assert token in text, token


def test_linux_sidecar_overlay_merges_over_default_config(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    path = _write(tmp_path, default_config_toml())
    (tmp_path / "c2m.linux.toml").write_text(
        (repo / "sidecar" / "c2m.linux.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    linux = load_config(path, platform="linux")
    assert linux.sandbox.enabled is False
    assert linux.generator.model == _QWEN
    assert linux.judge.model == _GEMMA
    assert linux.figures.enabled is False
    assert linux.figures.describer.model == _QWEN
    assert linux.figures.describer.serve == ("sidecar/serve.sh", "describer")
    assert linux.readers["paddleocr-vl"].serve == ("sidecar/serve.sh", "paddleocr-vl")
    assert linux.readers["glm-ocr"].serve == ("sidecar/serve.sh", "glm-ocr")
    assert family_warning(linux.proxy.model, [linux.generator.model]) is None
    assert linux.decontamination.embedding.model == "Qwen/Qwen3-Embedding-4B"
    assert linux.decontamination.embedding.revision is None


def test_platform_config_toml_writes_linux_defaults_without_touching_macos(tmp_path: Path) -> None:
    base = default_config_toml("darwin")
    assert platform_config_toml(base, platform="darwin") == base

    linux_text = platform_config_toml(base, platform="linux")
    assert '# serve = ["mlx_lm.server"' not in linux_text
    assert '# serve = ["sidecar/serve.sh", "teacher"]' in linux_text
    assert '# serve = ["sidecar/serve.sh", "judge"]' in linux_text
    linux = load_config(_write(tmp_path, linux_text), platform="linux")
    assert linux.sandbox.enabled is False
    assert linux.readers["glm-ocr"].model == "zai-org/GLM-OCR"
    assert linux.figures.enabled is False
    assert linux.figures.describer.model == _QWEN
    assert linux.generator.model == _QWEN
    assert linux.judge.model == _GEMMA
    assert linux.proxy.model == "mlx-community/gemma-4-e2b-it-4bit"
    assert linux.describe.model == _QWEN
    assert linux.generator.serve == ()
    assert linux.judge.serve == ()


def test_linux_sidecar_overlay_merges_over_minimal_config(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    path = _write(tmp_path, "")
    (tmp_path / "c2m.linux.toml").write_text(
        (repo / "sidecar" / "c2m.linux.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    linux = load_config(path, platform="linux")
    assert linux.sandbox.enabled is False
    assert linux.figures.enabled is False
    assert linux.readers["paddleocr-vl"].kind == "layout"
    assert linux.readers["paddleocr-vl"].base_url == "http://127.0.0.1:8002/v1"
    assert linux.readers["paddleocr-vl"].license == "Apache-2.0"
    assert linux.readers["paddleocr-vl"].serve == ("sidecar/serve.sh", "paddleocr-vl")
    assert linux.readers["glm-ocr"].base_url == "http://127.0.0.1:8001/v1"
    assert linux.readers["glm-ocr"].prompt == "Text Recognition:"
    assert linux.readers["glm-ocr"].serve == ("sidecar/serve.sh", "glm-ocr")
    assert family_warning(linux.proxy.model, [linux.generator.model]) is None
    assert linux.decontamination.embedding.model == "Qwen/Qwen3-Embedding-4B"
    assert linux.decontamination.embedding.revision is None


def test_sandbox_platform_defaults_spans_port_and_default_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert SpansConfig().base_url == "http://127.0.0.1:8005/v1"
    assert SpansConfig().base_url != GeneratorConfig().base_url
    text = default_config_toml("darwin")
    assert "uv sync --frozen --extra spans" in text
    assert 'base_url = "http://127.0.0.1:8005/v1"' in text
    assert text.index('# serve = ["sidecar/serve.sh", "judge"]') < text.index(
        '# serve = ["mlx_lm.server", "--model", "mlx-community/Qwen4-35B-A3B-4bit"]'
    )
    assert "vision recipes" in text
    assert "on a Mac, `c2m serve-embeddings`" not in text

    monkeypatch.setattr(sys, "platform", "linux")
    assert SandboxConfig().enabled is False
    assert WorkspaceConfig().sandbox.enabled is False
    linux_text = default_config_toml()
    assert "[sandbox]\nenabled = false" in linux_text
    assert _load(tmp_path, linux_text) == WorkspaceConfig()


def test_serve_model_checks_judge_family_only_for_judge_role(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        f'[generator]\nmodel = "{_QWEN}"\nrevision = "96ea0a85"\n'
        f'[judge]\nmodel = "mlx-community/Qwen4-35B-A3B-4bit"\nrevision = "abcd1234"\n',
    )
    served = serve_model.served_for(path, "generator")
    assert served.model == _QWEN
    with pytest.raises(ConfigError, match=r"judge .*qwen.*deep generator"):
        serve_model.served_for(path, "judge")
