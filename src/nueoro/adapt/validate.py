"""Fidelity checks V1–V9 (design §7, R8) and the fallback rules.

Each check is a pure function returning error messages written so they can be fed back to the
LLM. `check_sentences` / `check_aids` combine them and say which sentences failed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from nueoro.ingest.placeholders import placeholders_in
from nueoro.models import AidsOutput, Sentence, SentenceAdaptation, SentencesOutput
from nueoro.nlp.readability import flesch_reading_ease, word_count
from nueoro.nlp.terms import term_in_text

_NUMBER = re.compile(r"(?<![\w\[])\d+(?:[.,]\d+)*(?![\w\]])")
_MARKUP = re.compile(
    r"<\s*/?\s*[a-zA-Z][^>]*>|\*\*|__|`|^\s*#{1,6}\s|^\s*[-*•]\s|^\s*\d+\.\s", re.M
)


def _numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUMBER.findall(text)]


# ---------------------------------------------------------------- individual checks


def v1_schema(parse_error: str | None) -> list[str]:
    return [f"Output does not match the schema: {parse_error}"] if parse_error else []


def v2_ids(source: list[Sentence], out: list[SentenceAdaptation]) -> list[str]:
    want = [s.id for s in source]
    got = [s.id for s in out]
    errors = []
    missing = [i for i in want if i not in got]
    extra = [i for i in got if i not in want]
    dupes = sorted({i for i in got if got.count(i) > 1})
    if missing:
        errors.append(f"Missing sentence ids: {', '.join(missing)}. Return every id exactly once.")
    if extra:
        errors.append(f"Unknown sentence ids: {', '.join(extra)}. Use only the ids given.")
    if dupes:
        errors.append(f"Duplicated sentence ids: {', '.join(dupes)}.")
    if not (missing or extra or dupes) and got != want:
        errors.append("Sentences are out of order. Keep the input order.")
    return errors


def v3_key_terms(
    source: list[Sentence], out: dict[str, SentenceAdaptation], key_terms: list[str]
) -> dict[str, list[str]]:
    """Per sentence: key terms in the source sentence that its simplified text lost."""
    failures: dict[str, list[str]] = {}
    for s in source:
        a = out.get(s.id)
        if a is None:
            continue
        for term in key_terms:
            if term_in_text(term, s.text) and not term_in_text(term, a.simplified):
                failures.setdefault(s.id, []).append(
                    f"{s.id}: key term '{term}' is missing from the simplified text; keep it "
                    "exactly as written."
                )
    return failures


def v3_section_terms(simplified_text: str, key_terms: list[str]) -> list[str]:
    return [
        f"Key term '{t}' does not appear in the simplified text."
        for t in key_terms
        if not term_in_text(t, simplified_text)
    ]


def v4_numbers_placeholders(source: Sentence, adapted: SentenceAdaptation) -> list[str]:
    errors = []
    for p in placeholders_in(source.text):
        if p not in adapted.simplified:
            errors.append(f"{source.id}: placeholder {p} is missing; copy it exactly.")
    have = _numbers(adapted.simplified)
    for n in _numbers(source.text):
        if n in have:
            have.remove(n)
        else:
            errors.append(f"{source.id}: the number {n} is missing; keep every number.")
    return errors


def v5_readability(source_text: str, simplified_text: str, tolerance: float = 5.0) -> list[str]:
    if word_count(source_text) < 100:
        return []
    before = flesch_reading_ease(source_text)
    after = flesch_reading_ease(simplified_text)
    if after < before - tolerance:
        return [
            f"The simplified text is harder to read than the original (Flesch reading ease "
            f"{after:.0f} vs {before:.0f}). Use shorter sentences and more common words."
        ]
    return []


def v6_length(source: Sentence, adapted: SentenceAdaptation, ratio: float = 0.3) -> list[str]:
    if len(adapted.simplified.strip()) < ratio * len(source.text):
        return [
            f"{source.id}: the simplified text is much shorter than the original; it may have "
            "dropped content. Keep every claim."
        ]
    return []


def v7_figurative(
    source: Sentence, adapted: SentenceAdaptation
) -> tuple[SentenceAdaptation, list[str]]:
    """Drop figurative phrases not found verbatim in the source (warning, not a retry)."""
    keep, warnings = [], []
    for f in adapted.figurative:
        if f.phrase and f.phrase.lower() in source.text.lower():
            keep.append(f)
        else:
            warnings.append(f"{source.id}: dropped figurative phrase not in source: '{f.phrase}'")
    if len(keep) == len(adapted.figurative):
        return adapted, []
    return adapted.model_copy(update={"figurative": keep}), warnings


def v8_glossary(aids: AidsOutput, key_terms: list[str]) -> list[str]:
    defined = [g.term for g in aids.glossary]
    missing = [
        t
        for t in key_terms
        if not any(t.lower() == d.lower() or term_in_text(t, d) for d in defined)
    ]
    return [f"Glossary is missing key term '{t}'." for t in missing]


def v9_markup(label: str, text: str | None) -> list[str]:
    if text and _MARKUP.search(text):
        return [f"{label}: contains Markdown or HTML; return plain text only."]
    return []


def aids_shape(aids: AidsOutput) -> list[str]:
    """Length limits removed from the provider schema are enforced here (part of V1)."""
    errors = []
    if not 3 <= len(aids.key_points) <= 7:
        errors.append(f"key_points has {len(aids.key_points)} items; return 3 to 7.")
    if len(re.findall(r"[.!?](?:\s|$)", aids.preview.strip())) > 2:
        errors.append("preview is longer than 2 sentences.")
    if not aids.preview.strip():
        errors.append("preview is empty.")
    return errors


# ---------------------------------------------------------------- combined


@dataclass
class SentencesCheck:
    fatal: list[str] = field(default_factory=list)  # V1/V2: the batch cannot be used
    by_sentence: dict[str, list[str]] = field(default_factory=dict)  # V3/V4/V6/V9
    section: list[str] = field(default_factory=list)  # V5
    warnings: list[str] = field(default_factory=list)  # V7
    output: SentencesOutput | None = None  # with V7 applied

    @property
    def errors(self) -> list[str]:
        return self.fatal + [e for errs in self.by_sentence.values() for e in errs] + self.section

    @property
    def passed(self) -> bool:
        return not self.errors


def check_sentences(
    source: list[Sentence],
    parsed: SentencesOutput | None,
    parse_error: str | None,
    key_terms: list[str],
    readability_tolerance: float = 5.0,
) -> SentencesCheck:
    res = SentencesCheck()
    if parsed is None:
        res.fatal = v1_schema(parse_error or "no output")
        return res
    res.fatal = v2_ids(source, parsed.sentences)
    if res.fatal:
        return res

    cleaned = []
    for s, a in zip(source, parsed.sentences, strict=True):
        a, warns = v7_figurative(s, a)
        res.warnings.extend(warns)
        cleaned.append(a)
    res.output = SentencesOutput(sentences=cleaned)
    by_id = {a.id: a for a in cleaned}

    for sid, errs in v3_key_terms(source, by_id, key_terms).items():
        res.by_sentence.setdefault(sid, []).extend(errs)
    for s in source:
        a = by_id[s.id]
        errs = v4_numbers_placeholders(s, a) + v6_length(s, a)
        errs += v9_markup(s.id, a.simplified) + v9_markup(s.id, a.implicit)
        for f in a.figurative:
            errs += v9_markup(s.id, f.literal)
        if errs:
            res.by_sentence.setdefault(s.id, []).extend(errs)

    res.section = v5_readability(
        " ".join(s.text for s in source),
        " ".join(a.simplified for a in cleaned),
        readability_tolerance,
    )
    return res


@dataclass
class AidsCheck:
    fatal: list[str] = field(default_factory=list)  # V1 (incl. shape)
    missing_terms: list[str] = field(default_factory=list)  # V8
    markup: list[str] = field(default_factory=list)  # V9
    output: AidsOutput | None = None

    @property
    def errors(self) -> list[str]:
        return self.fatal + self.missing_terms + self.markup

    @property
    def passed(self) -> bool:
        return not self.errors


def check_aids(
    parsed: AidsOutput | None, parse_error: str | None, key_terms: list[str]
) -> AidsCheck:
    res = AidsCheck()
    if parsed is None:
        res.fatal = v1_schema(parse_error or "no output")
        return res
    res.fatal = aids_shape(parsed)
    res.output = parsed
    res.missing_terms = v8_glossary(parsed, key_terms)
    fields = [("preview", parsed.preview)] + [("key_points", k) for k in parsed.key_points]
    fields += [(f"glossary '{g.term}'", g.definition) for g in parsed.glossary]
    fields += [("steps", s) for s in parsed.steps or []]
    for label, text in fields:
        res.markup += v9_markup(label, text)
    res.markup = list(dict.fromkeys(res.markup))
    return res


# ---------------------------------------------------------------- fallback rules (design §7)


def fallback_sentences(
    source: list[Sentence], check: SentencesCheck
) -> tuple[list[SentenceAdaptation], list[str]]:
    """After the last attempt: whole batch falls back on V1/V2; else failing sentences do.

    Returns (sentences, flagged ids). A fallback sentence is the original, with no notes.
    """
    original = {s.id: SentenceAdaptation(id=s.id, simplified=s.text) for s in source}
    if check.fatal or check.output is None:
        return list(original.values()), [s.id for s in source]
    flagged = [s.id for s in source if s.id in check.by_sentence]
    out = [original[a.id] if a.id in check.by_sentence else a for a in check.output.sentences]
    return out, flagged


def fallback_aids(check: AidsCheck) -> tuple[AidsOutput | None, bool]:
    """After the last attempt: omit aids on V1 failure; drop markup-tainted entries otherwise.

    Returns (aids or None, flagged).
    """
    if check.fatal or check.output is None:
        return None, True
    aids = check.output
    if check.markup:
        clean = lambda t: not _MARKUP.search(t)  # noqa: E731
        aids = aids.model_copy(
            update={
                "key_points": [k for k in aids.key_points if clean(k)],
                "glossary": [g for g in aids.glossary if clean(g.definition)],
                "steps": [s for s in aids.steps if clean(s)] if aids.steps else aids.steps,
                "preview": aids.preview if clean(aids.preview) else "",
            }
        )
    return aids, bool(check.missing_terms or check.markup)
