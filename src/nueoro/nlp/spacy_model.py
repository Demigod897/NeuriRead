"""One shared spaCy pipeline."""

from __future__ import annotations

from functools import lru_cache

import spacy
from spacy.language import Language

from nueoro.ingest.placeholders import PLACEHOLDER


@lru_cache(maxsize=1)
def nlp() -> Language:
    model = spacy.load("en_core_web_sm")
    # Keep placeholders such as "[EQ1]" as single tokens.
    ruler = model.tokenizer
    ruler.token_match = _combine(ruler.token_match)
    return model


def _combine(existing):
    def match(text: str):
        if PLACEHOLDER.fullmatch(text):
            return True
        return existing(text) if existing else None

    return match
