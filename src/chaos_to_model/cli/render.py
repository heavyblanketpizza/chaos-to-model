from __future__ import annotations

import json
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.cells import cell_len, set_cell_size
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskID, TextColumn, TimeRemainingColumn
from rich.table import Table

from chaos_to_model.core.judging import CORRECTNESS, CRITERIA

if TYPE_CHECKING:
    from chaos_to_model.cli.deck.session import PostShowFactory, PostVerifyFactory
    from chaos_to_model.core.judging import Agreement, Gate
    from chaos_to_model.core.proxy import ArmComparison, Estimate
    from chaos_to_model.editions import WriteResult
    from chaos_to_model.export.bundle import ExportResult, Verification
    from chaos_to_model.inspection.views import PageView
    from chaos_to_model.inspection.write import AssetAudit
    from chaos_to_model.library import SearchResult
    from chaos_to_model.make import MakeReport
    from chaos_to_model.metadata_ops import EditionState, MetadataReport, MetadataShown
    from chaos_to_model.pipeline.runner import RunReport
    from chaos_to_model.proxy import Comparison, ProxyReport, ProxyRun
    from chaos_to_model.store.rows import CreatorName, PageSummary, QaPairRow, QualityClassifierRow
    from chaos_to_model.synthesis.judge import JudgeReport
    from chaos_to_model.synthesis.quality import LabelReport
    from chaos_to_model.synthesis.report import SynthesisReport
    from chaos_to_model.synthesis.vet import VetReport
    from chaos_to_model.workspace import (
        Check,
        CorpusReport,
        InspectedDocument,
        InspectedPage,
        PairAsset,
        ReviewItem,
        ShowResult,
        SigningKey,
        Status,
    )

out = Console(soft_wrap=True, emoji=False)
err = Console(stderr=True, soft_wrap=True, emoji=False)
_MAX_FAILURE_DETAIL = 120


def error(message: str) -> None:
    err.print(f"[bold red]c2m: error:[/] {escape(message)}", highlight=False)


def _noop_progress(_stage: str, _done: int, _total: int) -> None:
    return None


@contextmanager
def progress(  # noqa: PLR0913
    *,
    command: str = "c2m pipeline",
    workspace_root: Path | None = None,
    input_paths: Sequence[Path] = (),
    profile: str = "",
    sandbox: bool = True,
    post_show: PostShowFactory | None = None,
    post_verify: PostVerifyFactory | None = None,
) -> Generator[Callable[[str, int, int], None]]:
    if not err.is_terminal or err.is_dumb_terminal:
        yield _noop_progress
        return
    from chaos_to_model.cli import deck  # noqa: PLC0415

    if deck.can_cassette_deck(err):
        with deck.cassette_progress(
            err,
            command=command,
            workspace_root=workspace_root,
            input_paths=input_paths,
            profile=profile,
            sandbox=sandbox,
            post_show=post_show,
            post_verify=post_verify,
        ) as tracker:
            yield tracker
        return
    if deck.can_live_deck(err):
        with deck.live_progress(err, command=command) as deck_update:
            yield deck_update
        return
    bars = Progress(
        TextColumn("{task.description}", justify="right"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=err,
        transient=True,
        redirect_stdout=False,
    )
    tasks: dict[str, TaskID] = {}
    lock = threading.Lock()

    def update(stage: str, done: int, total: int) -> None:
        with lock:
            tid = tasks.get(stage)
            if tid is None:
                tid = bars.add_task(escape(stage), total=total)
                tasks[stage] = tid
                bars.update(tid, completed=done, total=total, visible=True)
            else:
                task = next((item for item in bars.tasks if item.id == tid), None)
                if task is not None and (done < task.completed or task.finished):
                    bars.reset(tid, total=total, completed=0, visible=True)
                    if done or total == 0:
                        bars.update(tid, completed=done, total=total, visible=True)
                else:
                    bars.update(tid, completed=done, total=total, visible=True)
            for other in bars.tasks:
                if other.id != tid and other.finished and other.visible:
                    bars.update(other.id, visible=False)

    with bars:
        yield update


def _table(title: str, columns: Sequence[str], *, left: int = 1) -> Table:
    table = Table(title=title, title_justify="left")
    for index, column in enumerate(columns):
        table.add_column(column, justify="left" if index < left else "right")
    return table


def report(run: RunReport) -> None:
    table = _table(
        f"run {escape(run.run_id)}", ("stage", "executed", "cached", "failed", "skipped", "seconds")
    )
    for stage in run.stages:
        name = escape(stage.name)
        table.add_row(
            f"{name} [yellow](stopped: server unavailable)[/]" if stage.tripped else name,
            str(stage.executed),
            str(stage.cached),
            f"[red]{stage.failed}[/]" if stage.failed else "0",
            str(stage.skipped),
            f"{stage.duration_s:.1f}",
        )
    out.print(table)
    if run.interrupted:
        err.print("[yellow]Interrupted. Finished work is saved; run again to resume.[/]")
    elif run.exit_code:
        err.print("[yellow]Some units failed. `c2m status --failures` shows why.[/]")


def status(snapshot: Status, *, failures: bool, throughput: bool) -> None:
    summary = Table.grid(padding=(0, 2))
    summary.add_row("documents", str(snapshot.documents))
    summary.add_row("accepted", str(snapshot.accepted))
    for reason, count in snapshot.quarantined.items():
        summary.add_row(f"quarantined: {escape(reason)}", str(count))
    if snapshot.assets:
        total_assets = sum(snapshot.assets.values())
        roles = ", ".join(f"{role} {count:,}" for role, count in snapshot.assets.items())
        opted = f", {snapshot.opted_out_assets:,} opted out" if snapshot.opted_out_assets else ""
        summary.add_row("assets", escape(f"{total_assets:,} ({roles}{opted})"))
    summary.add_row("pages awaiting review", str(snapshot.needs_review))
    out.print(summary)
    by_name = {stage.name: stage for stage in snapshot.stages}
    ordered = list(snapshot.outstanding) + [
        stage.name for stage in snapshot.stages if stage.name not in snapshot.outstanding
    ]
    stages = _table("stages", ("stage", "ok", "failed", "outstanding"))
    for name in ordered:
        stage = by_name.get(name)
        ok = 0 if stage is None else stage.ok
        failed = 0 if stage is None else stage.failed
        remaining = snapshot.outstanding.get(name)
        stages.add_row(escape(name), str(ok), str(failed), "-" if remaining is None else str(remaining))
    out.print(stages)
    if failures and snapshot.failures:
        out.print(_failures_table(snapshot.failures, snapshot.failure_details))
    if throughput and snapshot.throughput:
        table = _table("throughput", ("stage", "route", "units", "pages", "seconds", "pages/hour"), left=2)
        for entry in snapshot.throughput:
            table.add_row(
                escape(entry.stage),
                escape(entry.label or "-"),
                str(entry.units),
                str(entry.pages),
                f"{entry.seconds:.1f}",
                f"{entry.pages_per_hour:,.0f}",
            )
        out.print(table)


def _failures_table(failures: Mapping[str, int], details: Mapping[str, str]) -> Table:
    if not details:
        table = _table("failures", ("stage:code", "units"))
        for key, count in failures.items():
            table.add_row(escape(key), str(count))
        return table
    table = Table(title="failures", title_justify="left")
    table.add_column("stage:code", justify="left")
    table.add_column("units", justify="right")
    table.add_column("detail", justify="left", overflow="fold")
    for key, count in failures.items():
        detail = details.get(key, "")
        if len(detail) > _MAX_FAILURE_DETAIL:
            detail = detail[: _MAX_FAILURE_DETAIL - 1].rstrip() + "…"
        table.add_row(escape(key), str(count), escape(detail) if detail else "-")
    return table


def corpus(report: CorpusReport) -> None:
    summary = Table.grid(padding=(0, 2))
    summary.add_row("[bold]corpus[/]", "")
    summary.add_row("composed documents", str(report.documents))
    summary.add_row("works", f"{report.works} ({report.duplicate_documents} duplicate documents)")
    summary.add_row("characters", f"{report.chars:,}")
    summary.add_row(
        "characters per work", f"median {report.chars_per_work[0]:,}, largest {report.chars_per_work[1]:,}"
    )
    summary.add_row("boilerplate", f"{report.boilerplate_share:.1%} of block text")
    summary.add_row("opted out", str(report.opted_out))
    if report.opted_out_assets:
        summary.add_row("opted out assets", str(report.opted_out_assets))
    summary.add_row(
        "rights hints", f"{report.rights_hints} (unknown rights, license signals: view rights_hints)"
    )
    out.print(summary)
    sections: list[tuple[str, dict[str, int]]] = [
        ("languages (characters)", report.languages),
        ("works per split", report.splits),
        ("sensitivity (documents)", report.sensitivity),
        ("personal data (findings)", report.pii),
        ("rights (documents)", report.rights),
    ]
    if report.assets:
        sections.append(("assets (extracted)", report.assets))
    for title, counts in sections:
        _counts(title, counts)
    if report.quality:
        table = _table("quality (chunks)", ("signal", "p10", "p50", "p90"))
        for signal, quantiles in report.quality.items():
            table.add_row(escape(signal), *(f"{value:.3f}" for value in quantiles))
        out.print(table)


_SOURCES = ("human", "model", "embedded", "heading", "missing")


def metadata(report: MetadataReport) -> None:
    summary = Table.grid(padding=(0, 2))
    summary.add_row("[bold]metadata[/]", "")
    summary.add_row("documents", f"{report.documents:,}")
    required = escape(", ".join(report.require) or "none")
    summary.add_row("missing in the file", f"{report.missing_in_file:,} (required: {required})")
    summary.add_row("still missing", f"{report.still_missing:,} (after descriptions and decisions)")
    summary.add_row("descriptions", f"{report.described:,}")
    summary.add_row("tokens", f"{report.prompt_tokens:,} in, {report.completion_tokens:,} out")
    summary.add_row("files", f"{report.written:,} written, {report.restored:,} restored")
    out.print(summary)
    table = _table("fields (documents by source)", ("field", *_SOURCES))
    for name, counts in report.sources.items():
        table.add_row(escape(name), *(f"{counts.get(source, 0):,}" for source in _SOURCES))
    out.print(table)
    if report.failures:
        _counts("describe failures (documents)", report.failures)


def writes(results: Sequence[WriteResult]) -> None:
    if not results:
        return
    table = Table(title="files", title_justify="left")
    table.add_column("path", overflow="fold")
    table.add_column("outcome", no_wrap=True)
    table.add_column("detail", overflow="fold")
    for result in results:
        outcome = f"[red]{result.outcome}[/]" if result.outcome == "skipped" else result.outcome
        table.add_row(escape(result.path), outcome, escape(result.detail or "-"))
    out.print(table)


def unlisted(recipes: tuple[str, ...]) -> None:
    if recipes:
        named = escape(", ".join(recipes))
        listed = escape("[" + ", ".join(f'"{name}"' for name in recipes) + "]")
        err.print(
            f"[yellow]Note: no export profile lists {named}; add recipes = {listed} to a "
            "profile under exports in c2m.toml to export what they make.[/]"
        )


def synthesis(report: SynthesisReport) -> None:
    table = _table(
        f"synthesis · {escape(report.generator)}",
        ("recipe", "kind", "passages done", "accepted", "tokens out", "diversity"),
        left=2,
    )
    for recipe in report.recipes:
        table.add_row(
            escape(recipe.recipe),
            escape(recipe.kind),
            f"{recipe.done:,} of {recipe.selected:,}",
            f"{recipe.accepted:,} of {recipe.candidates:,}",
            f"{recipe.completion_tokens:,}",
            _fraction(recipe.diversity, ".3f"),
        )
    out.print(table)
    guards = _table("volume and collapse", ("recipe", "x source", "open alike", "self-BLEU", "frames"))
    for recipe in report.recipes:
        guards.add_row(
            escape(recipe.recipe),
            _fraction(recipe.ratio, ".2f"),
            _fraction(recipe.opening_repeat, ".2f"),
            _fraction(recipe.self_bleu, ".3f"),
            _fraction(recipe.templates, ".0%"),
        )
    out.print(guards)
    out.print(f"  source passages: {report.source_tokens:,} tokens", highlight=False)
    for cost in report.costs:
        estimate = "" if cost.usd is None else f", about ${cost.usd:,.2f}"
        out.print(
            f"  {escape(cost.model)}: {cost.requests:,} requests, {cost.prompt_tokens:,} tokens in, "
            f"{cost.completion_tokens:,} out, {cost.hours:,.2f} server hours{estimate}",
            highlight=False,
        )
    if report.recipes:
        from chaos_to_model.synthesis.report import OPENING_REPEAT_WARNING  # noqa: PLC0415

        for recipe in report.recipes:
            if recipe.opening_repeat is not None and recipe.opening_repeat > OPENING_REPEAT_WARNING:
                name = escape(recipe.recipe)
                out.print(
                    f"[yellow]Warning: {name}: {recipe.opening_repeat:.2f} of its outputs open alike, "
                    f"above {OPENING_REPEAT_WARNING}: its generator may be collapsing to a template.[/]"
                )
    _synthesis_notes(report)


def _synthesis_notes(report: SynthesisReport) -> None:
    for recipe in report.recipes:
        if recipe.reason is not None:
            _plain(f"  {recipe.recipe}: {recipe.reason}")
        if recipe.rejections:
            reasons = ", ".join(f"{check} {count:,}" for check, count in recipe.rejections.items())
            _plain(f"  {recipe.recipe} rejected by: {reasons}")
    for said in report.defaults:
        out.print(f"[yellow]Note: {escape(said)}.[/]")


def _fraction(value: float | None, spec: str) -> str:
    return "—" if value is None else format(value, spec)


_SUPPORT_COLUMNS = ("verdicts", "labels", "supp", "kappa", "AC1", "PABAK")
_SECOND_COLUMNS = ("spec", "FP/FN", "corr", "corr k", "corr AC1", "P(first)")


def judge(report: JudgeReport) -> None:
    summary = Table.grid(padding=(0, 2))
    summary.add_row("[bold]judge[/]", escape(report.judge))
    summary.add_row(
        "pairs judged",
        f"{report.judged:,} of {report.pairs:,} ({report.passed:,} supported, {report.split:,} split)",
    )
    if report.multimodal_judged > 0:
        summary.add_row(
            "multimodal judged",
            f"{report.multimodal_judged:,} ({report.multimodal_passed:,} supported)",
        )
    languages = ", ".join(
        f"{escape(language)} {count:,}" for language, count in report.labelled_languages.items()
    )
    summary.add_row(
        "labels",
        f"{report.labels:,} ({report.unsure:,} can't tell)" + (f": {languages}" if languages else ""),
    )
    summary.add_row("correctness labels", f"{report.correct_labels:,}")
    summary.add_row("trusted at", _gate(report.gate))
    out.print(summary)
    if report.agreements:
        support = Table(title="agreement with your labels", title_justify="left")
        support.add_column("judge", overflow="fold")
        support.add_column("lang", no_wrap=True)
        for column in _SUPPORT_COLUMNS:
            support.add_column(column, justify="right", no_wrap=True)
        support.add_column("trusted", justify="left", overflow="fold")

        details = Table(title="specificity, correctness, and order bias", title_justify="left")
        details.add_column("judge", overflow="fold")
        details.add_column("lang", no_wrap=True)
        for column in _SECOND_COLUMNS:
            details.add_column(column, justify="right", no_wrap=True)

        for found in report.agreements:
            trusted = report.trusted_languages(found)
            support.add_row(
                escape(found.judge),
                "all",
                *_support(found),
                "[green]" + escape(", ".join(trusted)) + "[/]" if trusted else "no",
            )
            details.add_row(escape(found.judge), "all", *_second(found, report.gate))
            for each in report.by_language(found.judge_id):
                support.add_row(
                    "",
                    escape(each.language or ""),
                    *_support(each),
                    "yes" if each.language in trusted else "",
                )
                details.add_row("", escape(each.language or ""), *_second(each, report.gate))
        out.print(support)
        out.print(details)
    _families(report)
    if report.same_model:
        err.print(
            "[yellow]The judge is the generator's own model; one from another family shares fewer of its "
            "blind spots (\\[judge] model in c2m.toml).[/]"
        )
    elif report.same_family:
        err.print(
            f"[yellow]The judge is of the generator's family ({escape(report.same_family)}), so it may share "
            "its blind spots: its agreement on that family's pairs is shown apart (\\[judge] model in "
            "c2m.toml).[/]"
        )
    _plain(_next_step(report))


def _gate(gate: Gate) -> str:
    return (
        f"{gate.min_labels:,} labels of each set, {gate.per_language_labels:,} in a language, a kappa of "
        f"{gate.min_kappa} on each there, or an AC1 of {gate.min_ac1} under skewed labels, once it rejects "
        f"{gate.min_specificity:.0%} of the {gate.min_negatives:,} or more pairs you reject there, and "
        f"P(first) within {gate.max_position_bias} of 0.5"
    )


def _support(found: Agreement) -> tuple[str, ...]:
    return (
        f"{found.verdicts:,}",
        f"{found.labels:,}",
        _fraction(found.prevalence, ".0%"),
        _kappa(found),
        _fraction(found.ac1, ".2f"),
        _fraction(found.pabak, ".2f"),
    )


def _second(found: Agreement, gate: Gate) -> tuple[str, ...]:
    correctness, p_first, bias = found.correctness, found.p_first, found.position_bias
    leaning = bias is not None and bias > gate.max_position_bias
    return (
        "—" if found.specificity is None else f"{found.specificity:.0%} of {found.negatives:,}",
        f"{found.false_pass:,}/{found.false_fail:,}",
        f"{correctness.labels:,}",
        _kappa(correctness),
        _fraction(correctness.ac1, ".2f"),
        "—" if p_first is None else (f"[red]{p_first:.2f}[/]" if leaning else f"{p_first:.2f}"),
    )


def _families(report: JudgeReport) -> None:
    families = {
        family: found for family, found in report.families.get(report.judge_id, {}).items() if found.labels
    }
    if not families:
        return
    table = Table(title="agreement by the generator's family", title_justify="left")
    table.add_column("family", overflow="fold")
    for column in (*_SUPPORT_COLUMNS, "spec", "FP/FN"):
        table.add_column(column, justify="right", no_wrap=True)
    for family, found in families.items():
        table.add_row(
            escape(family),
            *_support(found),
            "—" if found.specificity is None else f"{found.specificity:.0%} of {found.negatives:,}",
            f"{found.false_pass:,}/{found.false_fail:,}",
        )
    out.print(table)


def _next_step(report: JudgeReport) -> str:
    agreement = report.agreement
    if not report.pairs:
        return "No question-answer pair is accepted yet: `c2m synthesize` makes them."
    if report.judged < report.pairs:
        return f"{report.pairs - report.judged:,} pairs await a verdict: run `c2m judge`."
    labels = min(report.labels, report.correct_labels)
    if labels < report.gate.min_labels:
        return (
            f"Label {report.gate.min_labels - labels:,} more pairs with `c2m calibrate`, correct and "
            "supported; until then exports do not apply the judge's verdicts."
        )
    trusted = report.trusted
    if agreement is None or not trusted:
        few = [
            f"{found.language} {found.negatives:,}"
            for found in report.by_language(report.judge_id)
            if found.language is not None and found.negatives < report.gate.min_negatives
        ]
        if few:
            return (
                f"A language needs {report.gate.min_negatives:,} pairs you reject before the judge's "
                f"specificity there counts ({', '.join(few)} so far): label more pairs with `c2m calibrate`; "
                "until then exports do not apply its verdicts."
            )
        kappa = "undefined" if agreement is None else _kappa(agreement)
        correct = "undefined" if agreement is None else _kappa(agreement.correctness)
        bias = None if agreement is None else agreement.position_bias
        leaning = (
            ""
            if bias is None
            else f", and its verdicts lean {bias:.2f} towards one order of the evidence (P(first) - 0.5)"
        )
        return (
            f"The judge agrees with your labels at a kappa of {kappa} on support and {correct} on "
            f"correctness{leaning}, short of the gate in every language: exports do not apply its verdicts. "
            "Label more pairs, or try a judge from another family."
        )
    short = [
        found.language
        for found in report.by_language(report.judge_id)
        if found.language is not None and found.language not in trusted
    ]
    applied = (
        f"Exports apply the judge's verdicts to pairs in {', '.join(trusted)}: their sets keep only the "
        "pairs it found supported."
    )
    if short:
        applied += (
            f" Pairs in {', '.join(short)} stay unjudged until it is trusted there: `c2m calibrate` asks for "
            "them first."
        )
    return applied


def _kappa(agreement: Agreement) -> str:
    return _fraction(agreement.kappa, ".2f")


_VET_LABELS: dict[str, str] = {
    "answerable_without": "trivial",
    "necessary": "evidence not needed",
    "visual_necessary": "image not needed",
    "prose_necessary": "prose not needed",
    "difficulty_band": "outside difficulty band",
}


def vetted(report: VetReport) -> None:
    out.print(
        f"[bold]vetted[/] {report.pairs:,} accepted pairs ({report.unanswered:,} with no short answer, "
        "which are not vetted)",
        highlight=False,
    )
    ordered = [
        name for name in _VET_LABELS if name in {"answerable_without", "necessary"} or name in report.checks
    ]
    ordered.extend(sorted(name for name in report.checks if name not in _VET_LABELS))
    table = _table("checks", ("check", "asked", "passed", "failed"))
    for check in ordered:
        done, passed = report.checks.get(check, (0, 0))
        meaning = _VET_LABELS.get(check, "failed")
        table.add_row(escape(check), f"{done:,}", f"{passed:,}", f"{done - passed:,} {meaning}")
    out.print(table)
    if not report.checks:
        out.print("No pair is vetted yet: run `c2m vet` with the generator served.", highlight=False)


def quality_labels(report: LabelReport) -> None:
    table = _table("quality labels", ("labeller", "rubric", "labels", "scored", "scores 0-5"), left=2)
    for model, current, labels, scored, spread in report.labellers:
        scores = " ".join(f"{spread.get(score, 0):,}" for score in range(6))
        table.add_row(
            escape(model), "current" if current else "earlier", f"{labels:,}", f"{scored:,}", scores
        )
    out.print(table)
    if not report.labellers:
        out.print(
            "No chunk is labelled yet: run `c2m quality label` with the generator served.", highlight=False
        )


def quality_classifier(record: QualityClassifierRow, *, hint: bool = True) -> None:
    out.print(
        f"[bold]{escape(record.name)}[/] learned {record.labels:,} labels by {escape(record.labeller)} "
        f"({record.trained_on:,} trained on, {record.held_out:,} held out by document), "
        f"weights {record.weights_sha256[:16]}",
        highlight=False,
    )
    found = record.metrics
    if found is None:
        out.print("  no held-out documents: its agreement is unmeasured", highlight=False)
    else:
        _plain(
            f"  held out: mean error {_fraction(found.mae, '.3f')} points, "
            f"Spearman {_fraction(found.spearman, '.3f')}, Pearson {_fraction(found.pearson, '.3f')}; "
            f"{found.threshold} or better: precision {_fraction(found.precision, '.3f')}, "
            f"recall {_fraction(found.recall, '.3f')}, F1 {_fraction(found.f1, '.3f')}"
        )
    if hint:
        _plain(
            f'Set [quality] classifier = "{record.name}" in c2m.toml, then `c2m run` to score every chunk.'
        )


def rubric() -> None:
    out.print(f"[bold]A pair is correct when:[/] {CORRECTNESS}", highlight=False)
    out.print("[bold]A pair is supported when all three hold:[/]")
    for number, criterion in enumerate(CRITERIA, 1):
        out.print(f"  {number}. {criterion}", highlight=False)
    out.print(
        "For multimodal pairs with attached figures, check every visual claim directly against the "
        "figure image(s) (pass `--open` to view them).",
        highlight=False,
    )
    out.print(
        "Answer each with y (yes), n (no), s (can't tell), or q (quit); a pair that is not correct is not "
        "supported either. Every pair is saved once both are answered."
    )


def pair(  # noqa: PLR0913
    found: QaPairRow,
    *,
    labelled: int,
    needed: int,
    in_language: int,
    per_language: int,
    assets: Sequence[PairAsset] = (),
) -> None:
    language = f"{escape(found.language)} ({in_language:,} of {per_language:,})"
    out.print(
        f"\n[bold]{labelled:,} of {needed:,} labels[/] · {escape(found.recipe)} · {language} · "
        f"{found.id[:12]}",
        highlight=False,
    )
    if found.facets:
        facets = ", ".join(f"{facet.name}={facet.value}" for facet in found.facets)
        out.print(f"[bold]Facets:[/] {escape(facets)}", highlight=False)
    out.print(f"[bold]Question:[/] {escape(found.question)}", highlight=False)
    quotes = (*found.evidence, *(found.partner_evidence or ()))
    if quotes:
        out.print("[bold]Evidence:[/]")
        for number, quote in enumerate(quotes, 1):
            out.print(f"  {number}. {escape(quote.quote)}", highlight=False)
    if assets:
        out.print("[bold]Assets:[/]")
        for number, asset in enumerate(assets, 1):
            caption = f' — "{escape(asset.caption)}"' if asset.caption else ""
            location = escape(str(asset.path)) if asset.path is not None else "[yellow]missing in CAS[/]"
            out.print(
                f"  {number}. {escape(f'[{asset.role}]')} {asset.asset_sha256[:12]}{caption} · {location}",
                highlight=False,
            )
    if not quotes and not assets:
        _plain(f"Evidence: (none quoted; inspect with `c2m inspect {found.doc_sha256[:12]}`)")
    if found.rationale:
        out.print(f"[bold]Rationale:[/] {escape(found.rationale)}", highlight=False)
    out.print(f"[bold]Answer:[/] {escape(found.answer)}", highlight=False)
    out.print(f"[bold]Short answer:[/] {escape(found.short_answer or '(none)')}", highlight=False)


def _counts(title: str, counts: dict[str, int]) -> None:
    table = _table(title, ("value", "count"))
    for key, count in counts.items():
        table.add_row(escape(key), f"{count:,}")
    out.print(table)


def exported(result: ExportResult) -> None:
    state = "unchanged" if result.unchanged else "written"
    signed = "signed" if result.signed else "unsigned"
    _plain(f"Export {result.profile} {state}, {signed}: {result.path}")
    splits = ", ".join(f"{split} {rows:,}" for split, rows in result.rows.items()) or "none"
    _plain(
        f"  rows: {splits} · documents {result.documents:,} · works {result.works:,} · "
        f"characters {result.chars:,} · id {result.export_id}"
    )
    if result.image_count > 0 or result.set_assets > 0:
        _plain(f"  images: {result.image_count:,} embedded, {result.set_assets:,} staged assets")
    _exported_sets(result)
    if result.tokens:
        ids = ", ".join(f"{split} {count:,}" for split, count in result.tokens.items())
        _plain(f"  token ids: {ids} (tokens/)")
    _judged(result)
    _exported_recipe_notes(result)


def _exported_sets(result: ExportResult) -> None:
    if result.sets:
        sets_line = ", ".join(f"{name} {rows:,}" for name, rows in result.sets.items())
        details: list[str] = []
        if result.trainer:
            details.append(f"trainer {result.trainer}")
        if result.verifiers:
            verifiers = ", ".join(f"{name} {count:,}" for name, count in sorted(result.verifiers.items()))
            details.append(f"verifiers {verifiers}")
        suffix = f" ({'; '.join(details)})" if details else ""
        _plain(f"  sets: {sets_line}{suffix}")
    if result.set_assets > 0 and result.trainer == "mlx":
        err.print(
            '[yellow]Note: this export stages multimodal assets with trainer = "mlx"; '
            'set trainer = "mlx-vlm" for multimodal training.[/]'
        )
    if result.visual_decontaminated > 0:
        _plain(f"  visual decontamination: {result.visual_decontaminated:,} removed")
    if result.missing_images_pairs > 0:
        err.print(
            f"[yellow]Warning: {result.missing_images_pairs:,} multimodal pairs were dropped because "
            "their context images were missing or opted out.[/]"
        )


def _exported_recipe_notes(result: ExportResult) -> None:
    if result.missing_recipes:
        err.print(
            f"[yellow]Nothing current to export from {escape(', '.join(result.missing_recipes))}; "
            "run `c2m synthesize`.[/]"
        )
    if result.unlisted_recipes:
        listed = ", ".join(f'"{name}"' for name in result.unlisted_recipes)
        table = escape(f"[exports.{result.profile}]")
        err.print(
            f"[yellow]{escape(', '.join(result.unlisted_recipes))} made output this export leaves out; "
            f"add recipes = {escape(f'[{listed}]')} to {table} in c2m.toml to include it.[/]"
        )


def _judged(result: ExportResult) -> None:
    judge = result.judge
    if judge is None:
        return
    trusted = [found for found in judge.judges if found.judge_id in judge.trusted]
    if trusted:
        where = "; ".join(
            f"{found.judge} in {', '.join(judge.trusted_languages.get(found.judge_id, ())) or 'all'}"
            for found in trusted
        )
        _plain(f"  judged: the sets keep the pairs found supported by {where}")
        if result.unjudged:
            err.print(
                f"[yellow]{result.unjudged:,} pairs have no verdict from a trusted judge and were left out; "
                "run `c2m judge`.[/]"
            )
        if judge.ungated:
            kept = ", ".join(f"{count:,} in {language}" for language, count in judge.ungated.items())
            err.print(
                f"[yellow]Pairs no judge is trusted for were kept unjudged ({escape(kept)}): label them with "
                "`c2m calibrate`.[/]"
            )
        return
    if not judge.judges:
        err.print("[yellow]No judge has graded these pairs yet; run `c2m judge` and `c2m calibrate`.[/]")
        return
    measured = "; ".join(
        f"{found.judge} at kappa {_kappa(found)} on {found.labels:,} labels" for found in judge.judges
    )
    err.print(
        f"[yellow]No judge is trusted yet ({escape(measured)}; trusted at {judge.min_labels:,} labels and a "
        f"kappa of {judge.min_kappa}), so no verdict was applied: label pairs with `c2m calibrate`.[/]"
    )


def verified(directory: Path, result: Verification) -> None:
    signer = f"signed by {result.signed_by[:16]}…" if result.signed_by else "unsigned"
    _plain(f"verified {directory}: {result.files} files, {signer}, id {result.export_id}")


def made(report: MakeReport) -> None:
    if report.created:
        _plain(f"Initialized a c2m workspace at {report.root}")
    table = _table(
        f"make {escape(report.profile)}", ("step", "executed", "cached", "failed", "skipped", "seconds")
    )
    for step in report.steps:
        if step.run is not None:
            table.add_row(*_step_row(step.name, step.run))
    out.print(table)
    lines = _made_summary(report)
    width = max(len(label) for label, _ in lines)
    for label, line in lines:
        _plain(f"{label:<{width}}  {line}")
    if report.export is not None:
        _judged(report.export)
        _exported_recipe_notes(report.export)
    if report.key is not None:
        _plain("Created a signing key, since there was none:")
        keygen(report.key)
    if report.stopped is not None:
        stopped = escape(report.stopped)
        if _resumable_stop(report.stopped):
            err.print(
                f"[yellow]Stopped at {stopped}. Finished work is kept: the next run goes on from here.[/]"
            )
        else:
            err.print(f"[yellow]Stopped at {stopped}.[/]")


def _resumable_stop(stopped: str) -> bool:
    return not (stopped.startswith("export:") and "selects no rows" in stopped)


def _step_row(name: str, run: RunReport) -> tuple[str, ...]:
    stages = run.stages
    failed = sum(stage.failed for stage in stages)
    shown = escape(name)
    return (
        f"{shown} [yellow](stopped)[/]" if any(stage.tripped for stage in stages) else shown,
        f"{sum(stage.executed for stage in stages):,}",
        f"{sum(stage.cached for stage in stages):,}",
        f"[red]{failed:,}[/]" if failed else "0",
        f"{sum(stage.skipped for stage in stages):,}",
        f"{sum(stage.duration_s for stage in stages):.1f}",
    )


def _made_summary(report: MakeReport) -> list[tuple[str, str]]:
    status, result = report.status, report.export
    quarantined = sum(status.quarantined.values())
    found = f"{status.documents:,} found, {status.accepted:,} accepted, {quarantined:,} quarantined"
    lines = [("workspace", str(report.root)), ("documents", found + _reasons(status.quarantined))]
    if result is not None:
        state = "unchanged" if result.unchanged else "written"
        signed = "signed" if result.signed else "unsigned"
        lines += [
            ("export", f"{result.path} ({state}, {signed})"),
            ("rows", _counted(result.rows)),
            ("sets", _counted(result.sets)),
        ]
        if result.image_count > 0 or result.set_assets > 0:
            lines.append(("images", f"{result.image_count:,} embedded, {result.set_assets:,} staged assets"))
        if result.unchecked_rights:
            unchecked = f"{result.unchecked_rights:,} of {result.documents:,} documents never checked"
            lines.append(("rights", f"{unchecked}: not for publishing (`c2m rights` asserts them)"))
    if (verification := report.verification) is not None:
        lines.append(("verified", f"{verification.files:,} files, id {verification.export_id}"))
    return lines + [("" if index else "skipped", line) for index, line in enumerate(_made_skips(report))]


def _made_skips(report: MakeReport) -> list[str]:
    status, result = report.status, report.export
    skipped = [f"{step.name}: {step.skipped}" for step in report.steps if step.skipped is not None]
    excluded: Mapping[str, int] = {} if result is None else result.excluded
    if left_out := {reason: count for reason, count in excluded.items() if count}:
        skipped.append(f"documents the profile leaves out{_reasons(left_out)}")
    if status.failures:
        skipped.append(f"units that failed{_reasons(status.failures)}: `c2m status --failures` shows why")
    if status.needs_review:
        skipped.append(f"{status.needs_review:,} pages awaiting OCR review: `c2m review list`")
    return skipped


def _reasons(counts: Mapping[str, int]) -> str:
    return f" ({', '.join(f'{reason} {count:,}' for reason, count in counts.items())})" if counts else ""


def _counted(counts: Mapping[str, int]) -> str:
    return " · ".join(f"{name} {count:,}" for name, count in counts.items()) or "none"


_METRICS = {
    "loglik": "nats per character of the gold answer: the decision metric",
    "exact": "greedy reply scored by the export's verifier (exact, numeric, bbox_iou, or anls)",
    "contains": "greedy reply holds the answer and copies no passage",
}
_VARIANTS = {
    "open": "the exported task: passage shown",
    "closed": "no passage: the work named",
    "distractor": "another work's passage: abstaining is right",
    "twin_number": "one number changed throughout",
    "twin_insert": "one irrelevant sentence added",
}


def proxy(report: ProxyReport) -> None:
    for result in report.runs:
        _proxy_run(result.run, result.path, reused=result.reused)
    if report.comparison is not None:
        _compared(report.comparison)
    if report.arm_comparisons:
        _arms(report.arm_comparisons)
    for warning in report.family_warnings:
        err.print(f"[yellow]Warning: {escape(warning)}[/]", highlight=False)


def _proxy_run(run: ProxyRun, path: Path, *, reused: bool) -> None:
    _plain(f"Proxy run {'reused' if reused else 'trained'}: {path}")
    loss = "" if run.train_loss is None else f" · final train loss {run.train_loss:.3f}"
    trainer = f" · {run.trainer}" if run.trainer else ""
    _plain(
        f"  student {run.student.model}@{run.student.revision[:12]}{trainer} · "
        f"{run.config.iters:,} steps of {run.config.batch_size} rows{loss}"
    )
    first_estimate = next(
        (estimate for estimate in (run.scores.get("open") or {}).values()),
        next((estimate for metrics in run.scores.values() for estimate in metrics.values()), None),
    )
    works = (
        first_estimate.clusters
        if first_estimate is not None
        else len({question.work_id for question in run.questions})
    )
    _plain(
        f"  export {run.profile} {run.export_id[:16]} · {run.train_rows:,} training rows · "
        f"{len(run.questions):,} held-out questions from {works:,} works"
    )
    _proxy_scores(run.scores)
    for variant in run.scores:
        _plain(f"  {variant:<12}{_VARIANTS.get(variant, '')}")
    for metric, label in _METRICS.items():
        _plain(f"  {metric:<12}{label}")
    _proxy_details(run)


def _proxy_scores(scores: Mapping[str, Mapping[str, Estimate]]) -> None:
    metric_names = tuple(dict.fromkeys(name for metrics in scores.values() for name in metrics))
    if not metric_names:
        return
    table = _table(
        "scores by variant, 95% intervals clustered by work",
        ("variant", "n", *(escape(name) for name in metric_names)),
    )
    for variant, metrics in scores.items():
        first = next(iter(metrics.values()), None)
        if first is None:
            continue
        cells = [
            f"{estimate.mean:.3f} {escape(_interval(estimate, '.3f'))}"
            if (estimate := metrics.get(name)) is not None
            else "—"
            for name in metric_names
        ]
        table.add_row(escape(variant), f"{first.n:,}", *cells)
    out.print(table)


def _proxy_details(run: ProxyRun) -> None:
    if (delta := run.multimodal_delta) is not None:
        _plain(
            f"  multimodal delta (n={delta.acc_image.n:,}, {delta.acc_image.clusters:,} works): "
            f"acc_image {delta.acc_image.mean:.3f} {_interval(delta.acc_image, '.3f')} · "
            f"acc_blind {delta.acc_blind.mean:.3f} {_interval(delta.acc_blind, '.3f')} · "
            f"modality_gain {delta.modality_gain.mean:+.3f} {_interval(delta.modality_gain, '+.3f')} · "
            f"text_leakage {delta.text_leakage.mean:.3f} {_interval(delta.text_leakage, '.3f')}"
        )
    for source, metrics in run.sources.items():
        if metrics:
            parts = " · ".join(
                f"{name} {estimate.mean:.3f} {_interval(estimate, '.3f')}"
                for name, estimate in metrics.items()
            )
            _plain(f"  source {source}: {parts}")
    for twin, metrics in run.gaps.items():
        if metrics:
            parts = " · ".join(
                f"{name} {estimate.mean:+.3f} {_interval(estimate, '+.3f')}"
                for name, estimate in metrics.items()
            )
            _plain(f"  gap open - {twin}: {parts}")
    if (found := run.abstention) is not None:
        _plain(
            f"  abstention F1 {_fraction(found.f1, '.3f')}: refused {found.refused:,} of "
            f"{found.gold_abstain:,} distractors and {found.gold_answer:,} answerable questions"
        )
    tainted = run.contamination
    _plain(
        f"  contamination: {tainted.flagged:,} of {tainted.checked:,} questions share a {tainted.window}-"
        f"character window with a training row"
        + (" (clean-subset scores in run.json)" if tainted.flagged else "")
    )
    if (seen := run.memorization) is not None:
        from chaos_to_model.proxy import PREFIX_SHARE  # noqa: PLC0415

        _plain(
            f"  memorization: the student completes {seen.mean:.1%} of {seen.n:,} held-out questions "
            f"from their first {PREFIX_SHARE:.0%}"
        )


def _compared(comparison: Comparison) -> None:
    table = Table(
        title="second against first: paired differences, intervals clustered by work", title_justify="left"
    )
    for column in ("variant", "metric", "paired", "first", "second", "difference", "95% interval", "verdict"):
        table.add_column(column, justify="left" if column in {"variant", "metric", "verdict"} else "right")
    unpaired = 0
    works = 0
    for compared in comparison.variants:
        unpaired += compared.only_first + compared.only_second
        for found in compared.metrics:
            difference = found.difference
            works = max(works, difference.clusters)
            verdict = (
                "no interval: one work"
                if difference.low is None
                else ("second better" if difference.mean > 0 else "second worse")
                if difference.excludes_zero
                else "no difference"
            )
            table.add_row(
                escape(compared.variant),
                escape(found.metric),
                f"{compared.paired:,}",
                f"{found.first:.3f}",
                f"{found.second:.3f}",
                f"{difference.mean:+.3f}",
                escape(_interval(difference, "+.3f")),
                verdict,
            )
    out.print(table)
    if unpaired:
        err.print(f"[yellow]{unpaired:,} questions only one run asked are left out of the comparison.[/]")
    if works < 30:  # noqa: PLR2004
        err.print(f"[yellow]With {works} works the interval is optimistic: hold out more works.[/]")


def _arms(comparisons: Sequence[ArmComparison]) -> None:
    table = Table(
        title="representation arms: paired differences against baseline, intervals clustered by work",
        title_justify="left",
    )
    columns = (
        "candidate",
        "baseline",
        "n",
        "baseline mean",
        "candidate mean",
        "difference",
        "95% interval",
        "verdict",
    )
    for column in columns:
        align = "left" if column in {"candidate", "baseline", "verdict"} else "right"
        table.add_column(column, justify=align)
    works = 0
    for arm in comparisons:
        difference = arm.difference
        works = max(works, difference.clusters)
        verdict = (
            "no interval: one work"
            if difference.low is None
            else ("candidate better" if difference.mean > 0 else "candidate worse")
            if difference.excludes_zero
            else "no difference"
        )
        table.add_row(
            escape(arm.candidate),
            escape(arm.baseline),
            f"{difference.n:,}",
            f"{arm.baseline_mean.mean:.3f}",
            f"{arm.candidate_mean.mean:.3f}",
            f"{difference.mean:+.3f}",
            escape(_interval(difference, "+.3f")),
            verdict,
        )
    out.print(table)
    if works < 30:  # noqa: PLR2004
        err.print(f"[yellow]With {works} works the interval is optimistic: hold out more works.[/]")


def _interval(estimate: Estimate, spec: str) -> str:
    if estimate.low is None or estimate.high is None:
        return "—"
    return f"[{estimate.low:{spec}}, {estimate.high:{spec}}]"


def keygen(key: SigningKey) -> None:
    _plain(f"Signing key: {key.private} (keep it private)")
    _plain(f"Public key:  {key.public} (publish it with your exports)")
    _plain(f"Fingerprint: {key.fingerprint}")


def show(result: ShowResult) -> None:
    out.print(f"[bold]{escape(result.table)}[/]")
    for key, value in result.row.items():
        if key != "lineage":
            out.print(f"  {escape(key)}: {_compact(value)}", highlight=False)
    if result.steps:
        out.print("[bold]lineage[/]")
        for step in result.steps:
            model = f" model={step['model']}" if step.get("model") else ""
            _plain(f"  {step['op']} v{step['op_version']} {step['tool']}{model} run={step['run_id']}")
    if result.paths:
        out.print("[bold]found at[/]")
        for path in result.paths:
            _plain(f"  {path}")
    if result.rights is not None:
        _rights(result.rights)
    if result.metadata is not None:
        _metadata_shown(result.metadata)


def _rights(rights: dict[str, Any]) -> None:
    details = [f"evidence: {rights.get('evidence') or '-'}"]
    if rights.get("acquisition_method"):
        detail = f", {rights['acquisition']}" if rights.get("acquisition") else ""
        details.insert(0, f"acquired: {rights['acquisition_method']}{detail}")
    if rights.get("acquisition_path"):
        details.insert(0, f"from: {rights['acquisition_path']}")
    if rights.get("use_profile"):
        details.insert(0, f"uses: {rights['use_profile']}")
    if rights.get("jurisdiction"):
        details.insert(0, f"jurisdiction: {rights['jurisdiction']}")
    if rights.get("destroyed_at"):
        details.insert(0, f"destroyed: {rights['destroyed_at']}")
    out.print(
        f"[bold]rights[/] {escape(str(rights['status']))} ({escape('; '.join(details))})", highlight=False
    )


def _metadata_shown(shown: MetadataShown) -> None:
    effective = shown.effective
    described = f" described by {effective.described_by}" if effective.described_by else ""
    out.print(f"[bold]metadata[/]{escape(described)}", highlight=False)
    values = {
        "title": effective.title,
        "creators": "; ".join(map(_creator, effective.creators)) or None,
        "publisher": effective.publisher,
        "issued": effective.issued,
        "language": effective.language,
    }
    for name, value in values.items():
        source = getattr(effective, f"{name}_source")
        label = f"{name} ({source})" if source else name
        out.print(f"  {escape(label)}: {escape(value or '-')}", highlight=False)
    if shown.editions:
        out.print("[bold]editions[/]")
        for edition in shown.editions:
            state = _edition(edition, effective.doc_sha256)
            out.print(f"  {escape(edition.path)}: {escape(state)}", highlight=False)
    if shown.web:
        out.print("[bold]sent to the web[/] by the current description")
        for call in shown.web:
            _plain(f"  {call}")


def _creator(creator: CreatorName) -> str:
    kind = f"{creator.kind}, " if creator.kind else ""
    return f"{creator.name} ({kind}{creator.role})"


def _edition(edition: EditionState, doc: str) -> str:
    if edition.action is None or edition.at is None:
        return "never written"
    when = f"{edition.at.astimezone(UTC):%Y-%m-%d %H:%M} UTC by {edition.by}"
    if edition.action == "restore":
        return f"restored {when}"
    state = "current" if edition.current else f"stale: `c2m metadata write {doc[:12]}` brings it up to date"
    return f"written {when}, {state}"


def review_queue(items: Sequence[ReviewItem]) -> None:
    if not items:
        out.print("No pages are waiting for review.")
        return
    table = Table(title="pages awaiting review", title_justify="left")
    for column in ("DOC:PAGE", "readers", "best agreement", "provisional"):
        table.add_column(column, no_wrap=column == "DOC:PAGE")
    for item in items:
        best = max((score.sim for score in item.scores), default=0.0)
        target = f"{item.doc_sha256[:12]}:{item.page_no}"
        table.add_row(target, escape(", ".join(item.readers)), f"{best:.2f}", escape(item.selected_reader))
    out.print(table)
    out.print("Settle one with `c2m review resolve DOC:PAGE --pick READER`.")


def _assets_audit(audit: AssetAudit) -> None:
    if audit.total <= 0:
        return
    roles = ", ".join(f"{role} {count:,}" for role, count in audit.by_role.items())
    role_detail = f" ({roles})" if roles else ""
    _plain(f"  assets: {audit.total:,}{role_detail} · {audit.verified:,} verified")
    if audit.missing_in_cas > 0:
        err.print(f"[yellow]Warning: {audit.missing_in_cas:,} asset(s) missing in CAS.[/]", highlight=False)
    if audit.hash_mismatches > 0:
        err.print(
            f"[red]Warning: {audit.hash_mismatches:,} asset(s) failed SHA-256 verification.[/]",
            highlight=False,
        )


def inspected_page(inspected: InspectedPage) -> None:
    view = inspected.view
    _plain(
        f"{view.title or view.doc_sha256[:12]} · page {view.page_no} of {view.page_count} · {view.media_type}"
    )
    _plain(
        f"  read by {view.reader} (selected by {view.selected_by}) · parse route {view.parse_route or '—'}"
    )
    reason = f" — {view.route_reason}" if view.route_reason else ""
    _plain(
        f"  profile route {view.profile_route or '—'}{reason} · flags {', '.join(view.flags) or 'none'}"
        f" · screen {view.screen or 'not screened'}"
    )
    _plain(f"  base parse: {_summary(view.base_summary)}")
    if view.selected_by != "base":
        _plain(f"  {view.reader}: {_summary(view.summary)}")
    _plain(f"  {view.escalation}")
    for found in view.reasons:
        _plain(f"    - {found}")
    if view.resolution is not None:
        agreement = ", ".join(f"{score.a}/{score.b} {score.sim:.2f}" for score in view.resolution.scores)
        chosen = view.resolution.selected_reader
        settled = (
            f"no two agreed, so {chosen} is provisional"
            if view.resolution.needs_review
            else f"{view.resolution.method}, settled on {chosen}"
        )
        _plain(f"  resolution: {settled} ({agreement})")
    if view.needs_review:
        out.print("  [yellow]waiting for review: no two readers agreed[/]")
    if view.page_level:
        from chaos_to_model.inspection.views import PAGE_LEVEL  # noqa: PLC0415

        _plain(f"  {PAGE_LEVEL.format(reader=view.reader)}")
    _assets_audit(inspected.assets)
    _elements(view)
    if inspected.problem is not None:
        err.print(f"[yellow]The page could not be rendered:[/] {escape(inspected.problem)}", highlight=False)
    _plain(f"Wrote {inspected.html}")


def _summary(summary: PageSummary | None) -> str:
    if summary is None:
        return "no summary kept"
    scores = f"OCR {_fraction(summary.ocr_score, '.2f')} · layout {_fraction(summary.layout_score, '.2f')}"
    found = [
        name for name, present in (("table", summary.has_table), ("formula", summary.has_formula)) if present
    ]
    script = summary.dominant_script or "no script"
    return f"{scores} · {summary.char_count:,} chars · {script}" + (f" · {', '.join(found)}" if found else "")


def _elements(view: PageView) -> None:
    if not view.elements:
        _plain("  No elements in the page's reading.")
        return
    _plain(f"  {len(view.elements)} elements in reading order:")
    rows: list[tuple[str, str, str, str]] = []
    for number, element in enumerate(view.elements, start=1):
        box = element.bbox
        where = view.placed.get(element.id)
        rows.append(
            (
                str(number),
                element.label + (" (furniture)" if element.content_layer == "furniture" else ""),
                "no box" if box is None else f"{box.l:.0f},{box.t:.0f} to {box.r:.0f},{box.b:.0f} pt",
                "not in the composed text"
                if where is None
                else f"block {where.block_no}"
                + ("" if where.chunk_no is None else f", chunk {where.chunk_no}"),
            )
        )
    widths = [max(len(row[index]) for row in rows) for index in range(3)]
    room = max(out.width - 8, 32)
    for (number, kind, box, where), element in zip(rows, view.elements, strict=True):
        flat = " ".join(element.text.split())
        line = flat if cell_len(flat) <= room else set_cell_size(flat, room - 1).rstrip() + "…"
        _plain(f"  {number:>{widths[0]}}  {kind:<{widths[1]}}  {box:<{widths[2]}}  {where}")
        _plain(f"  {'':>{widths[0]}}  {line or '(no text)'}")


def inspected_document(inspected: InspectedDocument) -> None:
    view = inspected.view
    composition = view.composition
    pages = f"{len(view.pages)} pages · " if view.pages else "no pages · "
    _plain(
        f"{view.title or view.doc_sha256[:12]}: {pages}{composition.sections:,} sections · "
        f"{composition.blocks:,} blocks · {composition.chunks:,} chunks · {composition.chars:,} characters"
    )
    vlm = [page.page_no for page in view.pages if page.page_level]
    if vlm:
        _plain(f"  read by a page reader, page-level provenance: pages {', '.join(map(str, vlm))}")
    _assets_audit(inspected.assets)
    for page, problem in sorted(inspected.problems.items()):
        err.print(f"[yellow]Page {page} could not be rendered:[/] {escape(problem)}", highlight=False)
    _plain(f"Wrote {inspected.html}")


_CUTS = {
    "ngrams": "cut into runs of 2 and 3 characters, since it has Hangul",
    "words": "cut into stemmed words",
}


def indexing(_stage: str, done: int, total: int) -> None:
    if not done:
        err.print(f"Indexing {total:,} chunks for search.", highlight=False)


def search(result: SearchResult) -> None:
    if result.nothing is not None:
        _plain(result.nothing)
        return
    out.print(
        f"[bold]search[/] {escape(result.query)} · {_CUTS[result.cut.value]} · "
        f"the best {len(result.hits):,} of {result.chunks:,} chunks",
        highlight=False,
    )
    width = len(str(len(result.hits)))
    for hit in result.hits:
        where = f"{hit.document}{_pages(hit.pages)}"
        _plain(f"  {hit.rank:>{width}}  {where} · score {hit.score:.2f} · {hit.chunk_id}")
        _plain(f"  {'':>{width}}  {hit.snippet}")


def _pages(pages: Sequence[int]) -> str:
    if not pages:
        return ""
    if len(pages) == 1:
        return f" · page {pages[0]}"
    return f" · pages {pages[0]} to {pages[-1]}"


def _plain(text: str) -> None:
    out.print(text, markup=False, highlight=False)


def rows(columns: Sequence[str], records: Sequence[Sequence[Any]], more: bool) -> None:  # noqa: FBT001
    table = Table()
    for column in columns:
        table.add_column(escape(column))
    for record in records:
        table.add_row(*(_compact(value) for value in record))
    out.print(table)
    if more:
        err.print(f"[yellow]Showing the first {len(records)} rows; add LIMIT or pass --max-rows.[/]")


def checks(results: Sequence[Check]) -> None:
    for check in results:
        mark = "[green]ok[/]  " if check.ok else "[yellow]warn[/]" if check.optional else "[red]fail[/]"
        out.print(f"{mark} {escape(check.name)}: {escape(check.detail)}", highlight=False)


def _compact(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, dict | list | tuple):
        return escape(json.dumps(value, ensure_ascii=False, default=str))
    return escape(str(value))
