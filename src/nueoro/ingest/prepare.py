"""Prepare parsed sections for the LLM: mask, segment, extract key terms, batch (design §4.2)."""

from __future__ import annotations

from pydantic import BaseModel

from nueoro.ingest.placeholders import Masker
from nueoro.models import Document, Section, Sentence
from nueoro.nlp.segment import sentence_id, split_sentences
from nueoro.nlp.terms import extract_key_terms, term_in_text


def estimate_tokens(text: str) -> int:
    """Rough token count (≈4 characters per token for English)."""
    return max(1, len(text) // 4)


def prepare_section(section: Section, max_terms: int = 15) -> Section:
    """Fill sentences, key terms and placeholders. Idempotent for the same parsed section."""
    masker = Masker()
    sentences: list[Sentence] = []
    paragraphs: list[str] = []
    emphasis: list[str] = []
    sub_headings: list[str] = []

    def add(text: str) -> list[str]:
        ids = []
        for s in split_sentences(text):
            sid = sentence_id(section.order, len(sentences) + 1)
            sentences.append(Sentence(id=sid, text=s))
            ids.append(sid)
        return ids

    blocks = []
    for b in section.blocks:
        b = b.model_copy(deep=True)
        if b.type == "paragraph" and b.text:
            b.text = masker.mask(b.text)
            b.sentence_ids = add(b.text)
            paragraphs.append(b.text)
        elif b.type == "list" and b.items:
            b.items = [masker.mask(i) for i in b.items]
            b.item_sentence_ids = [add(i) for i in b.items]
            b.sentence_ids = [sid for ids in b.item_sentence_ids for sid in ids]
            paragraphs.append("\n".join(b.items))
        elif b.type == "heading" and b.text:
            sub_headings.append(b.text)
        emphasis.extend(b.emphasis)
        blocks.append(b)

    terms = extract_key_terms(
        paragraphs, headings=[section.heading, *sub_headings], emphasis=emphasis, limit=max_terms
    )
    return section.model_copy(
        update={
            "blocks": blocks,
            "sentences": sentences,
            "key_terms": terms,
            "placeholders": masker.mapping,
        }
    )


def prepare_document(doc: Document, max_terms: int = 15) -> Document:
    return doc.model_copy(
        update={"sections": [prepare_section(s, max_terms) for s in doc.sections]}
    )


class Batch(BaseModel):
    section_id: str
    index: int
    sentences: list[Sentence]
    key_terms: list[str]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)


def make_batches(section: Section, token_budget: int = 3000) -> list[Batch]:
    """Split a section's sentences into batches on paragraph boundaries (R2.4).

    A single paragraph larger than the budget becomes its own batch.
    """
    by_id = {s.id: s for s in section.sentences}
    groups = [[by_id[i] for i in b.sentence_ids] for b in section.blocks if b.sentence_ids]

    batches: list[list[Sentence]] = []
    cur: list[Sentence] = []
    cur_tokens = 0
    for g in groups:
        t = estimate_tokens(" ".join(s.text for s in g))
        if cur and cur_tokens + t > token_budget:
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.extend(g)
        cur_tokens += t
    if cur:
        batches.append(cur)

    out = []
    for i, sents in enumerate(batches):
        text = " ".join(s.text for s in sents)
        terms = [k for k in section.key_terms if term_in_text(k, text)]
        out.append(Batch(section_id=section.id, index=i, sentences=sents, key_terms=terms))
    return out
