"""Readability helpers wrapping textstat (R8.5)."""

from __future__ import annotations

import textstat

from nueoro.ingest.placeholders import PLACEHOLDER


def _clean(text: str) -> str:
    # Placeholders count as one short word each.
    return PLACEHOLDER.sub("item", text)


def word_count(text: str) -> int:
    return textstat.lexicon_count(_clean(text), removepunct=True)


def flesch_reading_ease(text: str) -> float:
    return float(textstat.flesch_reading_ease(_clean(text)))


def fk_grade(text: str) -> float:
    return float(textstat.flesch_kincaid_grade(_clean(text)))
