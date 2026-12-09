"""Evaluation harness (design §10, R15).

eval_data/*.json — one section per file:
    {"id", "subject", "source", "license", "heading", "paragraphs": [...],
     "emphasis": [...], "expected_terms": [...]}

`nueoro eval` adapts every section with a fresh store (no cache hits), then writes
eval_reports/{date}_{model}_{prompt_versions}.json and .md; `--export-review` adds a CSV with
rubric columns for human reviewers.
"""

from __future__ import annotations

import asyncio
import csv
import json
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from statistics import mean

from nueoro.adapt.pipeline import Context, adapt_section
from nueoro.config import Settings
from nueoro.ingest.placeholders import unmask
from nueoro.ingest.prepare import prepare_section
from nueoro.llm.client import LLMClient, make_client
from nueoro.llm.prompting import DEFAULT_VERSIONS
from nueoro.models import Block, Section, SectionAdaptation
from nueoro.nlp.readability import fk_grade, flesch_reading_ease
from nueoro.nlp.terms import missing_terms, term_in_text
from nueoro.store.db import Store

RUBRIC = ["accuracy_1to5", "completeness_1to5", "literalness_1to5", "clarity_1to5", "notes"]


@dataclass
class EvalSection:
    id: str
    subject: str
    heading: str
    paragraphs: list[str]
    expected_terms: list[str]
    emphasis: list[str] = field(default_factory=list)
    source: str = ""
    license: str = ""


def load_eval_set(folder: Path) -> list[EvalSection]:
    items = []
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        items.append(EvalSection(**{k: d[k] for k in EvalSection.__dataclass_fields__ if k in d}))
    return items


def to_section(e: EvalSection, order: int) -> Section:
    blocks = [Block(type="paragraph", text=p, emphasis=e.emphasis) for p in e.paragraphs]
    sec = Section(id=f"sec-{order}", order=order, heading=e.heading, level=2, blocks=blocks)
    return prepare_section(sec)


@dataclass
class SectionResult:
    id: str
    subject: str
    passed: bool
    attempts: int
    flagged_sentences: int
    sentences: int
    term_preservation: float  # expected terms kept in the adapted text, of those in the source
    lost_terms: list[str]
    extraction_recall: float  # expected terms found by our key-term extractor
    fre_before: float
    fre_after: float
    fkgl_before: float
    fkgl_after: float
    tokens_in: int
    tokens_out: int
    calls: int
    retried_calls: int
    errors: list[str]


async def evaluate(
    items: list[EvalSection], client: LLMClient, settings: Settings
) -> tuple[list[SectionResult], dict[str, tuple[Section, SectionAdaptation]]]:
    results: list[SectionResult] = []
    outputs: dict[str, tuple[Section, SectionAdaptation]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db", Path(tmp) / "uploads")
        sem = asyncio.Semaphore(settings.concurrency)

        async def one(i: int, e: EvalSection) -> None:
            sec = to_section(e, i + 1)
            doc_id = f"eval-{e.id}"
            store.create_document(doc_id, e.heading, e.id, "docx", [sec])
            ctx = Context(store, client, settings, document_id=doc_id)
            async with sem:
                ad = await adapt_section(ctx, sec)
            outputs[e.id] = (sec, ad)
            source = unmask(sec.text, sec.placeholders)
            adapted = " ".join(a.simplified for a in ad.sentences)
            expected_here = [t for t in e.expected_terms if term_in_text(t, source)]
            lost = missing_terms(expected_here, adapted)
            calls = store.calls(doc_id)
            results.append(
                SectionResult(
                    id=e.id,
                    subject=e.subject,
                    passed=ad.validation.passed,
                    attempts=ad.validation.attempts,
                    flagged_sentences=len(ad.flagged_sentence_ids),
                    sentences=len(sec.sentences),
                    term_preservation=1 - len(lost) / len(expected_here) if expected_here else 1.0,
                    lost_terms=lost,
                    extraction_recall=(
                        sum(
                            any(term_in_text(t, k) for k in sec.key_terms) for t in e.expected_terms
                        )
                        / len(e.expected_terms)
                        if e.expected_terms
                        else 1.0
                    ),
                    fre_before=flesch_reading_ease(source),
                    fre_after=flesch_reading_ease(adapted),
                    fkgl_before=fk_grade(source),
                    fkgl_after=fk_grade(adapted),
                    tokens_in=sum(c["tokens_in"] for c in calls),
                    tokens_out=sum(c["tokens_out"] for c in calls),
                    calls=len(calls),
                    retried_calls=sum(c["attempt"] > 1 for c in calls),
                    errors=ad.validation.errors,
                )
            )

        await asyncio.gather(*(one(i, e) for i, e in enumerate(items)))
        store.close()
    results.sort(key=lambda r: r.id)
    return results, outputs


def summarise(results: list[SectionResult], settings: Settings, model: str) -> dict:
    passed = [r for r in results if r.passed]
    tin = sum(r.tokens_in for r in results)
    tout = sum(r.tokens_out for r in results)
    calls = sum(r.calls for r in results)
    return {
        "date": date.today().isoformat(),
        "model": model,
        "prompt_versions": DEFAULT_VERSIONS,
        "sections": len(results),
        "subjects": sorted({r.subject for r in results}),
        "validation_pass_rate": len(passed) / len(results) if results else 0.0,
        "retry_rate": sum(r.retried_calls for r in results) / calls if calls else 0.0,
        "sections_needing_retry": sum(r.attempts > 1 for r in results),
        "key_term_preservation_passed": mean(r.term_preservation for r in passed)
        if passed
        else None,
        "key_term_preservation_all": mean(r.term_preservation for r in results)
        if results
        else None,
        "key_term_extraction_recall": mean(r.extraction_recall for r in results)
        if results
        else None,
        "flesch_change_mean": mean(r.fre_after - r.fre_before for r in results)
        if results
        else None,
        "fkgl_change_mean": mean(r.fkgl_after - r.fkgl_before for r in results)
        if results
        else None,
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": round(settings.cost(tin, tout), 4),
        "flagged_sections": [r.id for r in results if not r.passed or r.flagged_sentences],
        "release_gate": {
            "validation_pass_rate_ge_95": bool(results) and len(passed) / len(results) >= 0.95,
            "key_terms_100_on_passed": all(r.term_preservation == 1.0 for r in passed),
            "human_accuracy_ge_4_5": "pending human review",
        },
    }


def markdown(summary: dict, results: list[SectionResult]) -> str:
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    num = lambda x: "n/a" if x is None else f"{x:+.1f}"  # noqa: E731
    lines = [
        f"# Evaluation: {summary['model']}, prompts {summary['prompt_versions']}",
        "",
        f"Date {summary['date']} · {summary['sections']} sections · subjects: "
        f"{', '.join(summary['subjects'])}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Validation pass rate | {pct(summary['validation_pass_rate'])} |",
        f"| Retry rate (calls) | {pct(summary['retry_rate'])} |",
        "| Key-term preservation (passed sections) | "
        f"{pct(summary['key_term_preservation_passed'])} |",
        f"| Key-term preservation (all sections) | {pct(summary['key_term_preservation_all'])} |",
        f"| Key-term extraction recall | {pct(summary['key_term_extraction_recall'])} |",
        f"| Flesch reading ease change (higher is easier) | {num(summary['flesch_change_mean'])} |",
        f"| Grade level change (lower is easier) | {num(summary['fkgl_change_mean'])} |",
        f"| Tokens in / out | {summary['tokens_in']:,} / {summary['tokens_out']:,} |",
        f"| Cost | ${summary['cost_usd']:.4f} |",
        "",
        "## Release gate",
        "",
        *(f"- {k}: {v}" for k, v in summary["release_gate"].items()),
        "",
        "## Sections",
        "",
        "| Section | Subject | Passed | Attempts | Flagged | Terms kept | Lost terms | ΔFRE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.id} | {r.subject} | {'yes' if r.passed else 'no'} | {r.attempts} | "
            f"{r.flagged_sentences}/{r.sentences} | {pct(r.term_preservation)} | "
            f"{', '.join(r.lost_terms) or '-'} | {r.fre_after - r.fre_before:+.1f} |"
        )
    return "\n".join(lines) + "\n"


def export_review(path: Path, outputs: dict[str, tuple[Section, SectionAdaptation]]) -> None:
    """One row per sentence plus one per study aid, with empty rubric columns (R15.4)."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "section",
                "item",
                "original",
                "adaptation",
                "figurative",
                "implicit",
                "flagged",
                *RUBRIC,
            ]
        )
        for sid, (sec, ad) in sorted(outputs.items()):
            by_id = {a.id: a for a in ad.sentences}
            flagged = set(ad.flagged_sentence_ids)
            for s in sec.sentences:
                a = by_id.get(s.id)
                fig = "; ".join(f"{x.phrase} = {x.literal}" for x in a.figurative) if a else ""
                w.writerow(
                    [
                        sid,
                        s.id,
                        unmask(s.text, sec.placeholders),
                        a.simplified if a else "",
                        fig,
                        (a.implicit or "") if a else "",
                        "yes" if s.id in flagged else "",
                        *[""] * len(RUBRIC),
                    ]
                )
            if ad.aids:
                w.writerow([sid, "preview", "", ad.aids.preview, "", "", "", *[""] * len(RUBRIC)])
                w.writerow(
                    [
                        sid,
                        "key_points",
                        "",
                        " | ".join(ad.aids.key_points),
                        "",
                        "",
                        "",
                        *[""] * len(RUBRIC),
                    ]
                )
                for g in ad.aids.glossary:
                    w.writerow(
                        [
                            sid,
                            f"glossary: {g.term}",
                            "",
                            g.definition,
                            "",
                            "",
                            "",
                            *[""] * len(RUBRIC),
                        ]
                    )
                if ad.aids.steps:
                    w.writerow(
                        [
                            sid,
                            "steps",
                            "",
                            " | ".join(ad.aids.steps),
                            "",
                            "",
                            "",
                            *[""] * len(RUBRIC),
                        ]
                    )


def run(
    settings: Settings,
    data: Path,
    out: Path,
    limit: int | None = None,
    export: bool = False,
    client: LLMClient | None = None,
) -> tuple[dict, Path]:
    items = load_eval_set(data)[:limit] if limit else load_eval_set(data)
    if not items:
        raise FileNotFoundError(f"No evaluation sections in {data}")
    client = client or make_client(settings)
    results, outputs = asyncio.run(evaluate(items, client, settings))
    summary = summarise(results, settings, client.model)
    out.mkdir(parents=True, exist_ok=True)
    pv = "-".join(f"{k}{v}" for k, v in sorted(DEFAULT_VERSIONS.items()))
    stem = out / f"{summary['date']}_{client.model}_{pv}"
    stem.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "sections": [asdict(r) for r in results]}, indent=2)
    )
    stem.with_suffix(".md").write_text(markdown(summary, results))
    if export:
        export_review(Path(f"{stem}_review.csv"), outputs)
    return summary, stem


def main(args) -> int:
    overrides = {}
    if args.provider:
        overrides["llm_provider"] = args.provider
        if args.provider == "fake":
            overrides["llm_model"] = "fake-model"
    settings = Settings(**overrides)
    summary, stem = run(settings, Path(args.data), Path(args.out), args.limit, args.export_review)
    print((stem.with_suffix(".md")).read_text())
    print(
        f"wrote {stem}.json and {stem}.md"
        + (f" and {stem}_review.csv" if args.export_review else "")
    )
    return 0
