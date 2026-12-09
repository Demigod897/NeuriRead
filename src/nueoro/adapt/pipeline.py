"""Adaptation pipeline (design §4.5; R8, R9, R14, NFR-2, NFR-3).

Per section: cache check → sentences calls (one per batch) and one aids call, concurrently →
validate → retry with the errors (up to max_retries) → fall back → unmask → store.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from nueoro.adapt.validate import (
    check_aids,
    check_sentences,
    fallback_aids,
    fallback_sentences,
)
from nueoro.config import Settings
from nueoro.ingest.placeholders import unmask
from nueoro.ingest.prepare import Batch, estimate_tokens, make_batches
from nueoro.llm.client import LLMClient, LLMError
from nueoro.llm.prompting import DEFAULT_VERSIONS, aids_request, load_prompt, sentences_request
from nueoro.models import (
    AidsOutput,
    FigurativePhrase,
    GlossaryEntry,
    Section,
    SectionAdaptation,
    SentenceAdaptation,
    SentencesOutput,
    ValidationResult,
)
from nueoro.store.db import Store, cache_key, section_text_hash

log = logging.getLogger(__name__)


@dataclass
class Context:
    store: Store
    client: LLMClient
    settings: Settings
    document_id: str | None = None
    prompt_versions: dict[str, str] | None = None

    @property
    def versions(self) -> dict[str, str]:
        return self.prompt_versions or DEFAULT_VERSIONS


# ---------------------------------------------------------------- one call type with retries


async def _call_with_retries(ctx: Context, section_id: str, kind: str, schema, build, check):
    """Run one call, retrying with validator messages. Returns (last check, attempts)."""
    version = ctx.versions[kind]
    system = load_prompt(kind, version)
    errors: list[str] = []
    result = None
    attempts = 0
    for attempt in range(1, ctx.settings.max_retries + 2):
        attempts = attempt
        llm = await ctx.client.complete_json(system, build(errors), schema)
        result = check(llm.parsed, llm.parse_error)
        ctx.store.log_call(
            document_id=ctx.document_id,
            section_id=section_id,
            kind=kind,
            model=llm.model,
            prompt_version=version,
            attempt=attempt,
            tokens_in=llm.tokens_in,
            tokens_out=llm.tokens_out,
            latency_ms=llm.latency_ms,
            passed=result.passed,
            errors=result.errors,
        )
        if result.passed:
            break
        errors = result.errors
    return result, attempts


async def adapt_batch(ctx: Context, batch: Batch):
    sents = [{"id": s.id, "text": s.text} for s in batch.sentences]
    return await _call_with_retries(
        ctx,
        batch.section_id,
        "sentences",
        SentencesOutput,
        lambda errs: sentences_request(sents, batch.key_terms, errs),
        lambda parsed, err: check_sentences(
            batch.sentences, parsed, err, batch.key_terms, ctx.settings.readability_tolerance
        ),
    )


async def adapt_aids(ctx: Context, section: Section):
    return await _call_with_retries(
        ctx,
        section.id,
        "aids",
        AidsOutput,
        lambda errs: aids_request(section.heading, section.text, section.key_terms, errs),
        lambda parsed, err: check_aids(parsed, err, section.key_terms),
    )


# ---------------------------------------------------------------- section


def _unmask_sentence(a: SentenceAdaptation, m: dict[str, str]) -> SentenceAdaptation:
    return SentenceAdaptation(
        id=a.id,
        simplified=unmask(a.simplified, m),
        figurative=[
            FigurativePhrase(phrase=unmask(f.phrase, m), literal=unmask(f.literal, m))
            for f in a.figurative
        ],
        implicit=unmask(a.implicit, m) if a.implicit else None,
    )


def _unmask_aids(a: AidsOutput, m: dict[str, str]) -> AidsOutput:
    return AidsOutput(
        preview=unmask(a.preview, m),
        key_points=[unmask(k, m) for k in a.key_points],
        glossary=[
            GlossaryEntry(term=g.term, definition=unmask(g.definition, m)) for g in a.glossary
        ],
        steps=[unmask(s, m) for s in a.steps] if a.steps else None,
    )


def section_cache_key(ctx: Context, section: Section) -> tuple[str, str]:
    h = section_text_hash(section)
    return cache_key(h, ctx.versions, ctx.client.model), h


async def adapt_section(ctx: Context, section: Section) -> SectionAdaptation:
    key, text_hash = section_cache_key(ctx, section)
    cached = ctx.store.get_adaptation(key)
    if cached is not None:  # R9.3
        if ctx.document_id:
            ctx.store.link_adaptation(ctx.document_id, section.id, key)
        return cached

    if not section.sentences:  # only equations/tables/figures: nothing for the LLM
        adaptation = SectionAdaptation(
            section_id=section.id,
            sentences=[],
            aids=None,
            model=ctx.client.model,
            prompt_versions=ctx.versions,
            validation=ValidationResult(passed=True, attempts=0),
        )
    else:
        batches = make_batches(section, ctx.settings.token_budget)
        results = await asyncio.gather(
            adapt_aids(ctx, section), *(adapt_batch(ctx, b) for b in batches)
        )
        (aids_check, aids_attempts), batch_results = results[0], results[1:]

        sentences: list[SentenceAdaptation] = []
        flagged: list[str] = []
        errors: list[str] = []
        warnings: list[str] = []
        attempts = aids_attempts
        for b, (chk, n) in zip(batches, batch_results, strict=True):
            out, bad = fallback_sentences(b.sentences, chk)
            sentences += out
            flagged += bad
            errors += chk.errors
            warnings += chk.warnings
            attempts = max(attempts, n)
        aids, aids_flagged = fallback_aids(aids_check)
        errors += aids_check.errors

        m = section.placeholders
        adaptation = SectionAdaptation(
            section_id=section.id,
            sentences=[_unmask_sentence(a, m) for a in sentences],
            aids=_unmask_aids(aids, m) if aids else None,
            model=ctx.client.model,
            prompt_versions=ctx.versions,
            validation=ValidationResult(
                passed=not errors and not aids_flagged,
                errors=errors,
                warnings=warnings,
                attempts=attempts,
            ),
            flagged_sentence_ids=flagged,
        )

    ctx.store.put_adaptation(key, text_hash, adaptation)
    if ctx.document_id:
        ctx.store.link_adaptation(ctx.document_id, section.id, key)
    return adaptation


# ---------------------------------------------------------------- document


async def adapt_document(ctx: Context) -> str:
    """Adapt every section not yet done (resumable). Returns the final document status."""
    doc_id = ctx.document_id
    assert doc_id, "adapt_document needs a document_id"
    store = ctx.store
    store.set_document_status(doc_id, "adapting")
    statuses = store.section_statuses(doc_id)
    todo = [
        s
        for s in store.get_sections(doc_id)
        if statuses.get(s.id) not in ("done", "done_with_flags")
    ]
    sem = asyncio.Semaphore(ctx.settings.concurrency)

    async def run(section: Section) -> None:
        async with sem:
            store.set_section_status(doc_id, section.id, "adapting")
            try:
                a = await adapt_section(ctx, section)
            except LLMError as e:
                log.warning("section %s failed: %s", section.id, e)
                store.set_section_status(doc_id, section.id, "failed")
                return
            store.set_section_status(doc_id, section.id, "done_with_flags" if a.flagged else "done")

    tasks = [asyncio.ensure_future(run(s)) for s in todo]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        # Crash or cancellation: stop the other sections, and put any section still marked
        # "adapting" back to pending so a restart redoes only unfinished work (NFR-3).
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for sid, st in store.section_statuses(doc_id).items():
            if st == "adapting":
                store.set_section_status(doc_id, sid, "pending")
        raise

    p = store.progress(doc_id)
    if p["failed"] == p["total"]:
        status = "failed"
    elif p["failed"] or p["flagged"]:
        status = "done_with_flags"
    else:
        status = "done"
    store.set_document_status(doc_id, status)
    return status


# ---------------------------------------------------------------- cost (design §8, R1.6, R14.2)

PROMPT_OVERHEAD_TOKENS = 700  # system prompt + JSON framing per call
RETRY_ALLOWANCE = 1.15


def estimate_cost(sections: list[Section], settings: Settings) -> dict[str, float]:
    tokens_in = tokens_out = 0
    for s in sections:
        if not s.sentences:
            continue
        t = estimate_tokens(s.text)
        calls = 1 + len(make_batches(s, settings.token_budget))
        tokens_in += 2 * t + calls * PROMPT_OVERHEAD_TOKENS
        tokens_out += int(1.6 * t)
    tokens_in = int(tokens_in * RETRY_ALLOWANCE)
    tokens_out = int(tokens_out * RETRY_ALLOWANCE)
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "usd": round(settings.cost(tokens_in, tokens_out), 4),
    }


def actual_cost(store: Store, document_id: str, settings: Settings) -> dict[str, float]:
    tin, tout = store.token_totals(document_id)
    return {"tokens_in": tin, "tokens_out": tout, "usd": round(settings.cost(tin, tout), 4)}
