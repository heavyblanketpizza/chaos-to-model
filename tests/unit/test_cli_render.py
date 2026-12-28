import fcntl
import io
import math
import os
import pty
import re
import select
import struct
import termios
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rich.console import Console

from chaos_to_model.cli import render
from chaos_to_model.config import ProxyConfig
from chaos_to_model.core.judging import Agreement, Gate
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.core.proxy import ArmComparison, Estimate, MultimodalDelta
from chaos_to_model.export.bundle import ExportResult, Verification
from chaos_to_model.export.cards import JudgeSummary
from chaos_to_model.inspection.views import DocumentView, PageView
from chaos_to_model.inspection.write import AssetAudit, InspectedDocument, InspectedPage
from chaos_to_model.make import MakeReport, Step
from chaos_to_model.pipeline.runner import RunReport, StageReport
from chaos_to_model.proxy import (
    Comparison,
    Contamination,
    MetricDifference,
    ProxyReport,
    ProxyRun,
    RunResult,
    StudentIdentity,
    VariantComparison,
)
from chaos_to_model.store.rows import (
    ClassifierMetrics,
    CompositionRow,
    Evidence,
    Facet,
    LinearFeatures,
    PairScore,
    QaPairRow,
    QualityClassifierRow,
    make_object,
)
from chaos_to_model.synthesis.judge import JudgeReport
from chaos_to_model.synthesis.quality import LabelReport
from chaos_to_model.synthesis.report import GeneratorCost, RecipeReport, SynthesisReport
from chaos_to_model.synthesis.vet import VetReport
from chaos_to_model.workspace import (
    CorpusReport,
    PairAsset,
    ReviewItem,
    ShowResult,
    StageStatus,
    Status,
    Throughput,
)

_ANSI = re.compile(r"\x1b\[[?0-9;]*[A-Za-z]")
_DOC = "a" * 64
_ASSET = "b" * 64
_MISSING_ASSET = "c" * 64


def _capture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    width: int = 120,
    height: int = 40,
    terminal: bool = False,
) -> tuple[io.StringIO, io.StringIO]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    out_console = Console(
        file=out_buf, width=width, height=height, force_terminal=terminal, soft_wrap=True, emoji=False
    )
    err_console = Console(
        file=err_buf, width=width, height=height, force_terminal=terminal, soft_wrap=True, emoji=False
    )
    monkeypatch.setattr(render, "out", out_console)
    monkeypatch.setattr(render, "err", err_console)
    return out_buf, err_buf


def _capture_pty(
    monkeypatch: pytest.MonkeyPatch, width: int, height: int, action: Callable[[Console], None]
) -> str:
    monkeypatch.setenv("TERM", "xterm-256color")
    screen_side, program_side = pty.openpty()
    fcntl.ioctl(program_side, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
    received = bytearray()
    finished = threading.Event()

    def watch() -> None:
        while True:
            if select.select([screen_side], [], [], 0.02)[0]:
                try:
                    chunk = os.read(screen_side, 65536)
                except OSError:
                    return
                if not chunk:
                    return
                received.extend(chunk)
            elif finished.is_set():
                return

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        with os.fdopen(os.dup(program_side), "w", encoding="utf-8") as stream:
            console = Console(
                file=stream, width=width, height=height, force_terminal=True, soft_wrap=True, emoji=False
            )
            action(console)
            stream.flush()
    finally:
        finished.set()
        watcher.join(timeout=5)
        os.close(screen_side)
        os.close(program_side)
    return received.decode("utf-8", errors="replace")


def _estimate(
    mean: float,
    low: float | None = None,
    high: float | None = None,
    *,
    n: int = 20,
    clusters: int = 4,
) -> Estimate:
    return Estimate(mean=mean, low=low, high=high, n=n, clusters=clusters)


def _proxy_run(
    *,
    scores: dict[str, dict[str, Estimate]] | None = None,
    gaps: dict[str, dict[str, Estimate]] | None = None,
    sources: dict[str, dict[str, Estimate]] | None = None,
    delta: MultimodalDelta | None = None,
    trainer: str = "mlx-vlm 0.3.0",
) -> ProxyRun:
    return ProxyRun(
        run_id="1" * 64,
        export_id="2" * 64,
        export_path="/work/export",
        profile="research",
        student=StudentIdentity(model="org/student", revision="abcdef1234567890", license="Apache-2.0"),
        config=ProxyConfig(iters=10, batch_size=4),
        trainer=trainer,
        verifier="c2m.exact/1",
        sets=(),
        train_rows=16,
        train_loss=0.42,
        trained_tokens=1000,
        scores=scores if scores is not None else {},
        clean={},
        gaps=gaps if gaps is not None else {},
        abstention=None,
        sources=sources if sources is not None else {},
        contamination=Contamination(window=32, checked=0, flagged=0, by_variant={}),
        memorization=None,
        multimodal_delta=delta,
        questions=(),
    )


def _qa_pair(
    *,
    evidence: tuple[Evidence, ...] = (),
    partner_evidence: tuple[Evidence, ...] | None = None,
    facets: tuple[Facet, ...] = (),
    rationale: str | None = None,
) -> QaPairRow:
    return make_object(
        QaPairRow,
        producer="0" * 64,
        lineage=Lineage(sources=(), steps=()),
        recipe="interleaved_qa",
        context_id="ctx-1",
        doc_sha256=_DOC,
        sample=0,
        facets=facets,
        question="What does Figure 1 show?",
        answer="It shows rising throughput.",
        short_answer="rising throughput",
        evidence=evidence,
        language="en",
        generator_model="stub/model",
        revision="rev1",
        prompt_id="prompt1",
        seed=0,
        generation_id="gen1",
        finish_reason="stop",
        checks=(),
        accepted=True,
        rationale=rationale,
        partner_context_id="ctx-2" if partner_evidence is not None else None,
        partner_doc_sha256=_DOC if partner_evidence is not None else None,
        partner_evidence=partner_evidence,
    )


def test_progress_is_thread_safe_under_16_concurrent_threads_in_a_real_pty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = threading.Barrier(16)
    errors: list[BaseException] = []

    def run_in_pty(console: Console) -> None:
        monkeypatch.setattr(render, "err", console)
        with render.progress() as on_progress:

            def worker(idx: int) -> None:
                try:
                    barrier.wait(timeout=5)
                    on_progress("vet", idx, 100)
                    on_progress("parse", idx, 100)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(1, 17)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)
            on_progress("vet", 50, 100)
            on_progress("parse", 75, 100)
            time.sleep(0.18)

    raw = _capture_pty(monkeypatch, 80, 24, run_in_pty)
    assert not errors
    plain = _ANSI.sub("", raw).replace("\r\n", "\n")
    frames = [frame for frame in plain.split("\r") if "50/100" in frame or "75/100" in frame]
    assert frames, f"expected rendered progress frame in PTY output: {plain!r}"
    for frame in frames:
        assert frame.count("vet") <= 1, f"duplicate bar for vet in frame: {frame!r}"
        assert frame.count("parse") <= 1, f"duplicate bar for parse in frame: {frame!r}"
    assert "50/100" in plain
    assert "75/100" in plain


def test_progress_resets_cleanly_on_repeated_stage_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def run_in_pty(console: Console) -> None:
        monkeypatch.setattr(render, "err", console)
        with render.progress() as on_progress:
            on_progress("train", 0, 5)
            on_progress("train", 5, 5)
            time.sleep(0.03)
            on_progress("train", 1, 10)
            time.sleep(0.05)
            on_progress("train", 5, 10)
            time.sleep(0.18)

    raw = _capture_pty(monkeypatch, 80, 18, run_in_pty)
    plain = _ANSI.sub("", raw)
    assert "5/10" in plain
    matches = [line for line in plain.replace("\r", "\n").splitlines() if "5/10" in line]
    assert matches
    assert any("-:--:--" not in line and "0:00:" in line for line in matches), matches


def test_progress_hides_finished_stages_so_22_stages_do_not_clip_active_stage_at_80x18(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run_in_pty(console: Console) -> None:
        monkeypatch.setattr(render, "err", console)
        with render.progress() as on_progress:
            for index in range(1, 22):
                stage = f"stage_{index:02d}"
                on_progress(stage, 0, 2)
                on_progress(stage, 2, 2)
            on_progress("judge", 1, 5)
            time.sleep(0.2)

    raw = _capture_pty(monkeypatch, 80, 18, run_in_pty)
    plain = _ANSI.sub("", raw)
    lines = [line.strip() for line in plain.replace("\r", "\n").splitlines() if line.strip()]
    judge_lines = [line for line in lines if "judge" in line and "1/5" in line]
    assert judge_lines, f"active stage judge clipped on 80x18: {lines[-10:]}"
    assert "..." not in plain


def test_progress_on_non_tty_emits_zero_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    _, err_buf = _capture(monkeypatch, terminal=False)
    with render.progress() as on_progress:
        pass
    assert err_buf.getvalue() == ""
    with render.progress() as on_progress:
        on_progress("ingest", 0, 0)
        on_progress("parse", 1, 2)
    assert err_buf.getvalue() == ""


def test_vetted_renders_all_five_checks_and_escapes_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    out_buf, _ = _capture(monkeypatch, width=120)
    report = VetReport(
        pairs=20,
        unanswered=2,
        checks={
            "answerable_without": (18, 15),
            "necessary": (18, 14),
            "visual_necessary": (10, 8),
            "prose_necessary": (10, 7),
            "difficulty_band": (18, 12),
            "custom[1]": (4, 3),
        },
    )
    render.vetted(report)
    output = out_buf.getvalue()
    for expected in (
        "answerable_without",
        "3 trivial",
        "necessary",
        "4 evidence not needed",
        "visual_necessary",
        "2 image not needed",
        "prose_necessary",
        "3 prose not needed",
        "difficulty_band",
        "6 outside difficulty band",
        "custom[1]",
        "1 failed",
    ):
        assert expected in output, expected


def test_proxy_renders_multimodal_delta_trainer_sources_arms_warnings_and_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, err_buf = _capture(monkeypatch, width=160)
    delta = MultimodalDelta(
        acc_image=_estimate(0.85, 0.75, 0.95),
        acc_blind=_estimate(0.25, 0.15, 0.35),
        modality_gain=_estimate(0.60, 0.45, 0.75),
        text_leakage=_estimate(0.25, 0.15, 0.35),
    )
    run = _proxy_run(
        scores={
            "open": {
                "loglik": _estimate(-0.5, -0.7, -0.3),
                "exact": _estimate(0.8, 0.7, 0.9),
                "contains": _estimate(0.9, 0.8, 1.0),
            }
        },
        gaps={"twin_insert": {"exact": _estimate(0.4, 0.2, 0.6)}},
        sources={
            "own": {"exact": _estimate(0.8, 0.7, 0.9)},
            "alt": {"exact": _estimate(0.7, 0.6, 0.8)},
        },
        delta=delta,
        trainer="mlx-vlm 0.3.1",
    )
    arms = (
        ArmComparison(
            baseline="caption",
            candidate="figure",
            baseline_mean=_estimate(0.4, 0.3, 0.5),
            candidate_mean=_estimate(0.8, 0.7, 0.9),
            difference=_estimate(0.4, 0.25, 0.55),
        ),
    )
    report = ProxyReport(
        runs=(RunResult(run=run, path=Path("/work/proxy/run1"), reused=False),),
        comparison=None,
        arm_comparisons=arms,
        family_warnings=("proxy student 'org/gemma[4]' shares model family 'gemma'",),
    )
    render.proxy(report)
    output, errors = out_buf.getvalue(), err_buf.getvalue()
    for expected in (
        "mlx-vlm 0.3.1",
        "acc_image 0.850 [0.750, 0.950]",
        "acc_blind 0.250 [0.150, 0.350]",
        "modality_gain +0.600 [+0.450, +0.750]",
        "text_leakage 0.250 [0.150, 0.350]",
        "source own: exact 0.800 [0.700, 0.900]",
        "source alt: exact 0.700 [0.600, 0.800]",
        "gap open - twin_insert: exact +0.400 [+0.200, +0.600]",
        "representation arms",
        "figure",
        "caption",
        "candidate better",
        "bbox_iou",
    ):
        assert expected in output, expected
    assert "org/gemma[4]" in errors


def test_proxy_handles_empty_scores_missing_metrics_and_nan_inf_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, _ = _capture(monkeypatch, width=160)
    empty_run = _proxy_run(scores={})
    render.proxy(ProxyReport(runs=(RunResult(empty_run, Path("/work/empty"), reused=True),), comparison=None))
    assert "0 held-out questions from 0 works" in out_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    nan_est = _estimate(0.5, math.nan, math.nan)
    inf_est = _estimate(0.2, -math.inf, math.inf)
    mixed_run = _proxy_run(
        scores={
            "open": {"loglik": nan_est, "exact": inf_est, "contains": _estimate(0.5, 0.4, 0.6)},
            "closed[v1]": {"loglik": _estimate(-1.0, -1.2, -0.8), "contains": _estimate(0.1, 0.0, 0.2)},
        }
    )
    comparison = Comparison(
        first="1" * 64,
        second="2" * 64,
        variants=(
            VariantComparison(
                variant="open[test]",
                paired=10,
                only_first=0,
                only_second=0,
                metrics=(
                    MetricDifference(metric="exact[v1]", first=0.5, second=0.5, difference=nan_est),
                    MetricDifference(metric="loglik", first=-0.5, second=-0.4, difference=inf_est),
                ),
            ),
        ),
    )
    render.proxy(
        ProxyReport(runs=(RunResult(mixed_run, Path("/work/mixed"), reused=False),), comparison=comparison)
    )
    output = out_buf.getvalue()
    assert "[nan, nan]" in output
    assert "[-inf, +inf]" in output
    assert "[-inf, inf]" in output
    assert "closed[v1]" in output
    assert "open[test]" in output
    assert "exact[v1]" in output
    assert "—" in output


def test_judge_at_80_columns_preserves_counts_and_shows_multimodal_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, _ = _capture(monkeypatch, width=80)
    long_judge = "mlx-community/gemma-4-26B-A4B-it-qat-4bit@abc12345"
    overall = Agreement(
        judge=long_judge,
        judge_id="jid1",
        verdicts=288,
        true_pass=160,
        false_pass=5,
        false_fail=8,
        true_fail=30,
        correct_true_pass=165,
        correct_false_pass=4,
        correct_false_fail=6,
        correct_true_fail=28,
        ordered=100,
        first_only=6,
        second_only=4,
    )
    lang = overall.model_copy(update={"language": "en", "verdicts": 150})
    report = JudgeReport(
        judge=f"{long_judge} at http://127.0.0.1:8080/v1",
        judge_id="jid1",
        pairs=300,
        judged=288,
        passed=240,
        split=12,
        labels=203,
        unsure=3,
        correct_labels=203,
        labelled_languages={"en": 203},
        agreements=(overall,),
        languages=(lang,),
        families={"jid1": {"gemma": overall}},
        gate=Gate(
            min_labels=50,
            min_kappa=0.6,
            min_ac1=0.7,
            per_language_labels=20,
            min_specificity=0.7,
            min_negatives=10,
            max_position_bias=0.1,
        ),
        same_model=False,
        same_family=None,
        multimodal_judged=42,
        multimodal_passed=37,
    )
    render.judge(report)
    output = out_buf.getvalue()
    assert "multimodal judged" in output
    assert "42 (37 supported)" in output
    assert "288" in output
    assert "203" in output
    table_lines = [line for line in output.splitlines() if line.startswith(("┏", "┃", "┡", "│", "└"))]
    assert table_lines
    assert all(len(line) <= 80 for line in table_lines), table_lines
    assert all("…" not in line for line in table_lines), table_lines


def test_exported_and_made_render_multimodal_counts_verifiers_warnings_and_empty_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, err_buf = _capture(monkeypatch, width=140)
    result = ExportResult(
        export_id="e" * 64,
        profile="research",
        path=Path("/work/exports/research/eeeeeeeeeeeeeeee"),
        rows={},
        documents=4,
        works=3,
        chars=0,
        signed=False,
        unchanged=False,
        sets={"sft": 10, "rl": 8},
        image_count=12,
        set_assets=7,
        trainer="mlx",
        verifiers={"bbox_iou": 3, "exact": 5},
        visual_decontaminated=2,
        missing_images_pairs=1,
    )
    render.exported(result)
    output, errors = out_buf.getvalue(), err_buf.getvalue()
    assert "rows: none · documents 4" in output
    assert "images: 12 embedded, 7 staged assets" in output
    assert "trainer mlx; verifiers bbox_iou 3, exact 5" in output
    assert "visual decontamination: 2 removed" in output
    assert 'set trainer = "mlx-vlm"' in errors
    assert "1 multimodal pairs were dropped" in errors

    out_buf.truncate(0)
    out_buf.seek(0)
    status = Status(
        documents=4,
        accepted=4,
        quarantined={},
        stages=(StageStatus("ingest", 4, 0),),
        failures={},
        throughput=(),
        needs_review=0,
    )
    stage_report = StageReport(
        name="ingest",
        executed=4,
        cached=0,
        failed=0,
        transient_failed=0,
        skipped=0,
        tripped=False,
        duration_s=0.2,
    )
    made_report = MakeReport(
        root=Path("/work/ws"),
        profile="research",
        created=False,
        steps=(Step("ingest", RunReport(run_id="run-1", stages=(stage_report,), interrupted=False)),),
        status=status,
        export=result,
        verification=Verification(export_id=result.export_id, files=9, signed_by=None),
    )
    render.made(made_report)
    made_out = out_buf.getvalue()
    assert "images" in made_out
    assert "12 embedded, 7 staged assets" in made_out


def test_inspected_page_and_document_render_asset_audit_and_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, err_buf = _capture(monkeypatch, width=120)
    audit = AssetAudit(
        total=5,
        by_role={"chart": 2, "figure": 3},
        verified=3,
        missing_in_cas=1,
        hash_mismatches=1,
    )
    page_view = PageView(
        doc_sha256=_DOC,
        media_type="pdf",
        title="Multimodal Paper",
        page_no=1,
        page_count=2,
        reader="base",
        selected_by="base",
        needs_review=False,
        parse_id="p1",
        parse_route="standard",
        profile_route="standard",
        route_reason=None,
        flags=(),
        screen=None,
        ocr=False,
        base_summary=None,
        summary=None,
        reasons=(),
        resolution=None,
        review=None,
        frame=None,
        elements=(),
        figures=(),
    )
    inspected_pg = InspectedPage(
        view=page_view, html=Path("/work/page-0001.html"), image=None, problem=None, assets=audit
    )
    render.inspected_page(inspected_pg)
    assert "assets: 5 (chart 2, figure 3) · 3 verified" in out_buf.getvalue()
    assert "1 asset(s) missing in CAS" in err_buf.getvalue()
    assert "1 asset(s) failed SHA-256 verification" in err_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    err_buf.truncate(0)
    err_buf.seek(0)
    composition = make_object(
        CompositionRow,
        producer="0" * 64,
        lineage=Lineage(sources=(), steps=()),
        doc_sha256=_DOC,
        chars=500,
        blocks=2,
        sections=1,
        chunks=1,
        text_sha256="d" * 64,
        title="Multimodal Paper",
        page_frames=None,
    )
    doc_view = DocumentView(
        doc_sha256=_DOC,
        media_type="html",
        composition=composition,
        sections=(),
        blocks=(),
        chunks=(),
        elements={},
        pages=(),
    )
    inspected_doc = InspectedDocument(
        view=doc_view, html=Path("/work/index.html"), pages=(), problems={}, assets=audit
    )
    render.inspected_document(inspected_doc)
    assert "assets: 5 (chart 2, figure 3) · 3 verified" in out_buf.getvalue()
    assert "1 asset(s) missing in CAS" in err_buf.getvalue()
    assert "1 asset(s) failed SHA-256 verification" in err_buf.getvalue()


def test_status_and_corpus_show_unrun_outstanding_stages_and_assets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, _ = _capture(monkeypatch, width=120)
    snapshot = Status(
        documents=3,
        accepted=3,
        quarantined={},
        stages=(StageStatus("ingest", 3, 0),),
        failures={},
        throughput=(),
        needs_review=0,
        outstanding={"ingest": 0, "profile": 3, "assets": 3},
        assets={"figure": 4, "table": 2},
        opted_out_assets=1,
    )
    render.status(snapshot, failures=False, throughput=False)
    output = out_buf.getvalue()
    assert "6 (figure 4, table 2, 1 opted out)" in output
    stages_out = output[output.index("stages") :]
    assert "profile" in stages_out
    assert "assets" in stages_out
    assert stages_out.index("ingest") < stages_out.index("profile") < stages_out.index("assets")

    out_buf.truncate(0)
    out_buf.seek(0)
    corpus_report = CorpusReport(
        documents=3,
        works=3,
        duplicate_documents=0,
        chars=1200,
        languages={"en": 1200},
        splits={"train": 3},
        sensitivity={"public": 3},
        pii={},
        boilerplate_share=0.0,
        quality={},
        chars_per_work=(400, 500),
        rights={"public-domain": 3},
        opted_out=0,
        rights_hints=0,
        assets={"figure": 4, "table": 2},
        opted_out_assets=1,
    )
    render.corpus(corpus_report)
    corpus_out = out_buf.getvalue()
    assert "opted out assets" in corpus_out
    assert "assets (extracted)" in corpus_out
    assert "figure" in corpus_out


def test_pair_and_rubric_render_partner_evidence_assets_facets_rationale_and_empty_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    out_buf, _ = _capture(monkeypatch, width=120)
    render.rubric()
    rubric_out = out_buf.getvalue()
    assert "visual claim" in rubric_out
    assert "--open" in rubric_out

    out_buf.truncate(0)
    out_buf.seek(0)
    asset_path = tmp_path / "figure.png"
    asset_path.write_bytes(b"png")
    found = _qa_pair(
        evidence=(Evidence(quote="Primary quote [1].", start=0, end=18),),
        partner_evidence=(Evidence(quote="Partner quote [2].", start=0, end=18),),
        facets=(
            Facet(name="verifier_type", value="bbox_iou"),
            Facet(name="box", value="[0.1, 0.2, 0.5, 0.6]"),
        ),
        rationale="Step 1: check [0.1, 0.2, 0.5, 0.6] in chart.",
    )
    assets = (
        PairAsset(asset_sha256=_ASSET, role="chart", caption="Throughput [Q4]", path=asset_path),
        PairAsset(asset_sha256=_MISSING_ASSET, role="figure", caption=None, path=None),
    )
    render.pair(found, labelled=1, needed=10, in_language=1, per_language=5, assets=assets)
    pair_out = out_buf.getvalue()
    for expected in (
        "Primary quote [1].",
        "Partner quote [2].",
        "[chart]",
        _ASSET[:12],
        "Throughput [Q4]",
        str(asset_path),
        "missing in CAS",
        "verifier_type=bbox_iou",
        "[0.1, 0.2, 0.5, 0.6]",
        "Step 1: check [0.1, 0.2, 0.5, 0.6] in chart.",
    ):
        assert expected in pair_out, expected

    out_buf.truncate(0)
    out_buf.seek(0)
    bare = _qa_pair(evidence=(), partner_evidence=None)
    render.pair(bare, labelled=0, needed=10, in_language=0, per_language=5, assets=())
    assert f"c2m inspect {_DOC[:12]}" in out_buf.getvalue()


def test_rich_markup_payloads_in_synthesis_quality_and_export(monkeypatch: pytest.MonkeyPatch) -> None:
    out_buf, err_buf = _capture(monkeypatch, width=200)
    bad_close = "org/model[/v1]@rev"
    bad_tag = "org/model[fp8]@rev"
    bbox_str = "[0.1, 0.2, 0.5, 0.6]"
    code_ref = "[SFC20150811-86]"

    synth = SynthesisReport(
        generator=bad_close,
        recipes=(
            RecipeReport(
                recipe=bad_tag,
                kind="visual_ground",
                source="research",
                admitted=1,
                passages=1,
                selected=1,
                done=1,
                candidates=2,
                accepted=1,
                rejections={code_ref: 1},
                prompt_tokens=10,
                completion_tokens=20,
                diversity=0.5,
                reason=bbox_str,
                opening_repeat=0.9,
            ),
        ),
        defaults=(f"check {bad_close}",),
        source_tokens=100,
        costs=(
            GeneratorCost(
                model=bad_close,
                requests=1,
                prompt_tokens=10,
                completion_tokens=20,
                seconds=1.0,
                hours=0.01,
                usd=0.01,
            ),
        ),
    )
    render.synthesis(synth)
    assert "visual_ground" in out_buf.getvalue()
    for payload in (bad_close, bad_tag, bbox_str, code_ref):
        assert payload in out_buf.getvalue(), payload

    out_buf.truncate(0)
    out_buf.seek(0)
    render.quality_labels(LabelReport(labellers=((bad_close, True, 10, 10, {5: 10}),)))
    assert bad_close in out_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    classifier = QualityClassifierRow(
        id="qc1",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        name=bad_tag,
        rubric_id="r1",
        labeller=bad_close,
        labels=20,
        labels_sha256="1" * 64,
        trained_on=16,
        held_out=4,
        weights_sha256="2" * 64,
        features=LinearFeatures(),
        alpha=1.0,
        metrics=ClassifierMetrics(
            labels=4,
            mae=0.5,
            pearson=None,
            spearman=None,
            threshold=3,
            precision=None,
            recall=None,
            f1=None,
        ),
        library="scikit-learn",
        trained_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    render.quality_classifier(classifier)
    cls_out = out_buf.getvalue()
    assert bad_tag in cls_out
    assert bad_close in cls_out
    assert "None" not in cls_out
    assert "Spearman —" in cls_out

    out_buf.truncate(0)
    out_buf.seek(0)
    err_buf.truncate(0)
    err_buf.seek(0)
    judge_agreement = Agreement(
        judge=bad_close,
        judge_id="jid",
        verdicts=10,
        true_pass=6,
        false_pass=0,
        false_fail=0,
        true_fail=4,
        correct_true_pass=6,
        correct_true_fail=4,
    )
    export_result = ExportResult(
        export_id="f" * 64,
        profile="research",
        path=Path("/work/export"),
        rows={"train": 1},
        documents=1,
        works=1,
        chars=100,
        signed=False,
        unchanged=False,
        missing_recipes=(bad_close,),
        unlisted_recipes=(bad_tag,),
        judge=JudgeSummary(
            judges=(judge_agreement,),
            trusted=("jid",),
            min_labels=4,
            min_kappa=0.6,
            licenses={},
            trusted_languages={"jid": (code_ref,)},
            ungated={bbox_str: 2},
        ),
    )
    render.exported(export_result)
    assert bad_close in out_buf.getvalue()
    assert code_ref in out_buf.getvalue()
    assert bad_close in err_buf.getvalue()
    assert bad_tag in err_buf.getvalue()
    assert bbox_str in err_buf.getvalue()


def test_rich_markup_payloads_in_status_review_judge_and_show(monkeypatch: pytest.MonkeyPatch) -> None:
    out_buf, err_buf = _capture(monkeypatch, width=200)
    bad_close = "org/model[/v1]@rev"
    bad_tag = "org/model[fp8]@rev"
    bbox_str = "[0.1, 0.2, 0.5, 0.6]"
    code_ref = "[SFC20150811-86]"
    judge_agreement = Agreement(
        judge=bad_close,
        judge_id="jid",
        verdicts=10,
        true_pass=6,
        false_pass=0,
        false_fail=0,
        true_fail=4,
        correct_true_pass=6,
        correct_true_fail=4,
    )

    render.status(
        Status(
            documents=1,
            accepted=0,
            quarantined={code_ref: 1},
            stages=(StageStatus(bad_tag, 1, 0),),
            failures={f"{bad_close}:err": 1},
            throughput=(Throughput(bad_tag, bbox_str, 1, 1, 1.0),),
            needs_review=0,
        ),
        failures=True,
        throughput=True,
    )
    for payload in (bad_close, bad_tag, bbox_str, code_ref):
        assert payload in out_buf.getvalue(), payload

    out_buf.truncate(0)
    out_buf.seek(0)
    render.review_queue(
        [
            ReviewItem(
                doc_sha256=_DOC,
                page_no=1,
                resolution_id="res1",
                selected_reader=bad_close,
                readers=(bad_close, bad_tag),
                scores=(PairScore(a=bad_close, b=bad_tag, sim=0.5),),
            )
        ]
    )
    assert bad_close in out_buf.getvalue()
    assert bad_tag in out_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    err_buf.truncate(0)
    err_buf.seek(0)
    render.judge(
        JudgeReport(
            judge=bad_close,
            judge_id="jid",
            pairs=10,
            judged=10,
            passed=6,
            split=0,
            labels=10,
            unsure=0,
            correct_labels=10,
            labelled_languages={code_ref: 10},
            agreements=(judge_agreement,),
            languages=(judge_agreement.model_copy(update={"language": code_ref}),),
            families={"jid": {bad_tag: judge_agreement}},
            gate=Gate(
                min_labels=4,
                min_kappa=0.6,
                min_ac1=0.7,
                per_language_labels=4,
                min_specificity=0.7,
                min_negatives=2,
                max_position_bias=0.1,
            ),
            same_model=False,
            same_family=bbox_str,
        )
    )
    assert bad_close in out_buf.getvalue()
    assert bad_tag in out_buf.getvalue()
    assert code_ref in out_buf.getvalue()
    assert bbox_str in err_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    render.show(ShowResult(table=bad_tag, row={"value": code_ref}, steps=(), paths=(), rights=None))
    assert bad_tag in out_buf.getvalue()
    assert code_ref in out_buf.getvalue()


def test_status_failures_renders_detail_column_and_truncates_long_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, _ = _capture(monkeypatch, width=200)
    long_msg = "connection refused on port 8003 " + ("x" * 160)
    render.status(
        Status(
            documents=2,
            accepted=2,
            quarantined={},
            stages=(StageStatus("figures", 0, 2),),
            failures={"figures:describer_down": 2, "parse:partial": 1},
            throughput=(),
            needs_review=0,
            failure_details={"figures:describer_down": long_msg},
        ),
        failures=True,
        throughput=False,
    )
    output = out_buf.getvalue()
    assert "detail" in output
    assert "figures:describer_down" in output
    assert "connection refused on port 8003" in output
    assert "…" in output
    assert "x" * 140 not in output
    assert "parse:partial" in output


def test_exported_and_made_warn_on_unjudged_research_missing_recipes_and_nonresumable_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buf, err_buf = _capture(monkeypatch, width=160)
    empty_judge = JudgeSummary(
        judges=(),
        trusted=(),
        min_labels=200,
        min_kappa=0.6,
        licenses={},
        ungated={"en": 4},
    )
    unjudged_result = ExportResult(
        export_id="a" * 64,
        profile="research",
        path=Path("/work/exports/research/aaaaaaaaaaaaaaaa"),
        rows={"train": 2},
        documents=1,
        works=1,
        chars=200,
        signed=False,
        unchanged=False,
        judge=empty_judge,
        missing_recipes=("interleaved_qa",),
    )
    render.exported(unjudged_result)
    assert "No judge has graded these pairs yet" in err_buf.getvalue()
    assert "c2m judge" in err_buf.getvalue()
    assert "c2m calibrate" in err_buf.getvalue()
    assert "interleaved_qa" in err_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    err_buf.truncate(0)
    err_buf.seek(0)
    status = Status(
        documents=1,
        accepted=1,
        quarantined={},
        stages=(),
        failures={},
        throughput=(),
        needs_review=0,
    )
    render.made(
        MakeReport(
            root=Path("/work/ws"),
            profile="research",
            created=False,
            steps=(),
            status=status,
            export=unjudged_result,
        )
    )
    assert "No judge has graded these pairs yet" in err_buf.getvalue()
    assert "interleaved_qa" in err_buf.getvalue()

    err_buf.truncate(0)
    err_buf.seek(0)
    render.made(
        MakeReport(
            root=Path("/work/ws"),
            profile="quick",
            created=False,
            steps=(),
            status=status,
            stopped="export: profile 'quick' selects no rows: no documents",
        )
    )
    empty_stop = err_buf.getvalue()
    assert "Stopped at export:" in empty_stop
    assert "the next run goes on from here" not in empty_stop

    err_buf.truncate(0)
    err_buf.seek(0)
    render.made(
        MakeReport(
            root=Path("/work/ws"),
            profile="quick",
            created=False,
            steps=(),
            status=status,
            stopped="synthesize: the generator is not ready",
        )
    )
    resumable_stop = err_buf.getvalue()
    assert "Stopped at synthesize:" in resumable_stop
    assert "the next run goes on from here" in resumable_stop
