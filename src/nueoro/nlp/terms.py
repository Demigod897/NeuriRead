"""Key-term extraction and matching (design §4.2 step 3, R2.3; used by V3 and V8).

Deterministic: noun chunks and named entities, trimmed of determiners and vague modifiers, ranked
by in-section frequency with boosts for bold/italic source formatting and heading occurrence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

import textstat
from spacy.tokens import Span, Token

from nueoro.ingest.placeholders import PLACEHOLDER
from nueoro.nlp.spacy_model import nlp

GENERIC_NOUNS = {
    "way",
    "ways",
    "time",
    "times",
    "example",
    "examples",
    "part",
    "parts",
    "thing",
    "things",
    "result",
    "results",
    "number",
    "use",
    "type",
    "types",
    "lot",
    "fact",
    "case",
    "cases",
    "form",
    "kind",
    "kinds",
    "end",
    "point",
    "side",
    "set",
    "group",
    "item",
    "amount",
    "level",
    "area",
    "order",
    "place",
    "people",
    "someone",
    "something",
    "anything",
    "everything",
    "one",
    "ones",
    "other",
    "others",
    "first",
    "second",
    "next",
    "rest",
    "chapter",
    "section",
    "figure",
    "table",
    "equation",
    "page",
    "text",
    "book",
    "reader",
    "student",
    "students",
    "question",
    "answer",
    "idea",
    "term",
    "terms",
    "word",
    "words",
    "following",
    "today",
    "year",
    "years",
    "day",
    "measure",
    "tendency",
    "direction",
    "change",
    "changes",
    "unit",
    "sum",
    "value",
    "values",
    "object",
    "objects",
    "matter",
    "aspect",
    "role",
    "basis",
    "means",
    "range",
}
VAGUE_MODIFIERS = {
    "many",
    "much",
    "more",
    "most",
    "few",
    "several",
    "some",
    "any",
    "each",
    "every",
    "all",
    "both",
    "other",
    "another",
    "such",
    "same",
    "different",
    "certain",
    "various",
    "new",
    "own",
    "main",
    "important",
    "large",
    "small",
    "big",
    "little",
    "good",
    "bad",
    "great",
    "high",
    "low",
    "first",
    "second",
    "third",
    "last",
    "next",
    "previous",
    "following",
    "particular",
    "specific",
    "separate",
    "separated",
    "given",
    "typical",
    "real",
    "simple",
    "long",
    "short",
    "very",
}
TRIM_POS = {"DET", "PRON", "NUM", "PUNCT", "SYM", "CCONJ", "ADP", "PART", "AUX"}
SKIP_ENTS = {"DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"}


def _trim(tokens: list[Token]) -> list[Token]:
    def bad_lead(t: Token) -> bool:
        return (
            t.pos_ in TRIM_POS
            or t.lower_ in VAGUE_MODIFIERS
            or t.lemma_.lower() in VAGUE_MODIFIERS
            or (t.is_stop and t.pos_ not in ("NOUN", "PROPN"))
            or t.pos_ == "ADV"
        )

    while tokens and bad_lead(tokens[0]):
        tokens = tokens[1:]
    while tokens and (tokens[-1].pos_ in TRIM_POS or tokens[-1].is_punct):
        tokens = tokens[:-1]
    return tokens


def _key(tokens: list[Token]) -> str:
    return " ".join(t.lemma_.lower() for t in tokens)


def _display(tokens: list[Token]) -> str:
    out = ""
    for i, t in enumerate(tokens):
        keep_case = t.pos_ == "PROPN" or (t.text[1:] != t.text[1:].lower()) or t.text.isupper()
        word = t.text if keep_case and len(t.text) > 1 else t.text.lower()
        out += word + (t.whitespace_ if i < len(tokens) - 1 else "")
    return out


def _ok(tokens: list[Token]) -> bool:
    if not tokens:
        return False
    text = " ".join(t.text for t in tokens)
    if PLACEHOLDER.search(text) or len(text) < 3 or len(tokens) > 5:
        return False
    if tokens[-1].pos_ not in ("NOUN", "PROPN"):
        return False
    if len(tokens) == 1 and (tokens[0].lower_ in GENERIC_NOUNS or tokens[0].is_stop):
        return False
    return any(c.isalpha() for c in text)


def _candidates(span: Span) -> list[list[Token]]:
    parts: list[list[Token]] = [[]]
    for t in span:  # "price and quantity" → "price", "quantity"
        if t.pos_ == "CCONJ":
            parts.append([])
        else:
            parts[-1].append(t)
    if len(parts) > 1:
        return [c for p in parts for c in _candidates_of(p)]
    return _candidates_of(list(span))


def _candidates_of(tokens: list[Token]) -> list[list[Token]]:
    toks = _trim(tokens)
    if not _ok(toks):
        return []
    out = [toks]
    # Also the noun-only tail ("heritable traits" → "traits") so heads are counted on their own.
    tail = []
    for t in reversed(toks):
        if t.pos_ in ("NOUN", "PROPN"):
            tail.insert(0, t)
        else:
            break
    if 0 < len(tail) < len(toks) and _ok(tail):
        out.append(tail)
    return out


def extract_key_terms(
    paragraphs: list[str],
    headings: list[str] = (),
    emphasis: list[str] = (),
    limit: int = 15,
) -> list[str]:
    text = "\n\n".join(paragraphs)
    doc = nlp()(text)
    freq: Counter[str] = Counter()
    forms: dict[str, Counter[str]] = defaultdict(Counter)

    chunks = list(doc.noun_chunks)
    spans = chunks + [e for e in doc.ents if e.label_ not in SKIP_ENTS]
    # "X of Y" terms such as "law of demand" or "conservation of energy".
    for a, b in zip(chunks, chunks[1:], strict=False):
        if (
            b.start == a.end + 1
            and doc[a.end].lower_ == "of"
            and len(b) <= 2
            and a.root.lower_ not in GENERIC_NOUNS
            and b.root.lower_ not in GENERIC_NOUNS
            and not any(t.pos_ in ("DET", "NUM", "PRON") for t in b)
        ):
            spans.append(doc[a.start : b.end])
    seen: set[tuple[int, int]] = set()  # entities and noun chunks overlap; count a range once
    for span in spans:
        for toks in _candidates(span):
            rng = (toks[0].i, toks[-1].i)
            if rng in seen:
                continue
            seen.add(rng)
            k = _key(toks)
            freq[k] += 1
            forms[k][_display(toks)] += 1
    if not freq:
        return []

    head_keys = {
        _key(c) for h in headings for span in nlp()(h).noun_chunks for c in _candidates(span)
    }
    emph_keys = {_key(_tokens_of(e)) for e in emphasis if 0 < len(e.split()) <= 5}

    scores: dict[str, float] = {}
    protected: set[str] = set()
    for k, f in freq.items():
        s = float(f)
        if k in emph_keys:
            s += 3
            protected.add(k)
        if k in head_keys:
            s += 2
            protected.add(k)
        if " " in k:
            s += 0.5
        if any(_is_technical(w) for w in k.split()):
            s += 1
        scores[k] = s

    # Drop a shorter term that only ever occurs inside a longer kept term.
    for k in list(scores):
        if k in protected:
            continue
        for other in scores:
            if other != k and f" {k} " in f" {other} " and freq[k] <= freq[other]:
                scores[k] = -1
                break

    words = len(text.split())
    n = min(limit, max(5, words // 10))
    ranked = sorted((k for k in scores if scores[k] > 0), key=lambda k: (-scores[k], k))[:n]
    return [forms[k].most_common(1)[0][0] for k in ranked]


def _is_technical(word: str) -> bool:
    """Not on the Dale–Chall list of words familiar to most 4th-grade readers."""
    return len(word) > 3 and word.isalpha() and textstat.is_difficult_word(word)


def _tokens_of(text: str) -> list[Token]:
    return _trim(list(nlp()(text)))


# ---------------------------------------------------------------- matching (V3, V8, batching)


@lru_cache(maxsize=4096)
def _lemma_seq(text: str) -> tuple[str, ...]:
    return tuple(t.lemma_.lower() for t in nlp()(text) if not (t.is_space or t.is_punct))


def term_in_text(term: str, text: str) -> bool:
    """Case-insensitive match, exact or by lemma sequence (so "traits" matches "trait")."""
    if term.lower() in text.lower():
        return True
    t = _lemma_seq(term)
    s = _lemma_seq(text)
    if not t:
        return False
    n = len(t)
    return any(s[i : i + n] == t for i in range(len(s) - n + 1))


def missing_terms(terms: list[str], text: str) -> list[str]:
    return [t for t in terms if not term_in_text(t, text)]
