"""Sentence segmentation with stable IDs (design §4.2 step 2, R2.1).

ID format: s-{section_order}-{n}, n counting from 1 across the section's paragraphs and list
items in order. The same text always gives the same IDs.
"""

from __future__ import annotations

import re

from nueoro.nlp.spacy_model import nlp

# spaCy sometimes splits after these; we glue the pieces back together.
_NO_SPLIT_AFTER = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|cf|vs|approx|ca|Dr|Mr|Mrs|Ms|Prof|Fig|Eq|No|al|St)\.)$", re.I
)


def _continues(prev: str, nxt: str) -> bool:
    """True when spaCy split a sentence it should not have."""
    if _NO_SPLIT_AFTER.search(prev):  # "e.g.", "Fig." and similar
        return True
    if not re.search(r"[A-Za-z0-9\[]", nxt):  # a stray bracket or punctuation
        return True
    return nxt[:1].islower() and not prev.endswith((".", "!", "?", ":"))


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    raw = [s.text.strip() for s in nlp()(text).sents if s.text.strip()]
    merged: list[str] = []
    for s in raw:
        if merged and _continues(merged[-1], s):
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return merged


def sentence_id(section_order: int, n: int) -> str:
    return f"s-{section_order}-{n}"
