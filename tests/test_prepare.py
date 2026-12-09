import pytest

from nueoro.ingest.parse import parse
from nueoro.ingest.placeholders import Masker, placeholders_in, unmask
from nueoro.ingest.prepare import make_batches, prepare_document, prepare_section
from nueoro.models import Block, Section
from nueoro.nlp.readability import flesch_reading_ease, word_count
from nueoro.nlp.segment import split_sentences
from nueoro.nlp.terms import extract_key_terms, term_in_text
from tests.fixtures.terms_sections import SECTIONS

MASK_CASES = [
    "Energy is conserved, $E = mc^2$, as Einstein showed (Einstein, 1905).",
    "As shown in Figure 3.2 and Table 4, the rate doubles [12].",
    "See Equation 4 and \\(a^2 + b^2 = c^2\\) for the proof (Smith & Jones, 2019; Lee, 2020).",
    "Studies agree [1, 3-5] (Smith et al., 2019) with Fig. 2a and Section 1.4.",
    "Nothing to mask here, e.g. plain text.",
]


@pytest.mark.parametrize("text", MASK_CASES)
def test_mask_roundtrip(text):
    m = Masker()
    masked = m.mask(text)
    assert unmask(masked, m.mapping) == text


def test_mask_kinds():
    m = Masker()
    masked = m.mask(MASK_CASES[0] + " " + MASK_CASES[1])
    assert placeholders_in(masked) == ["[EQ1]", "[CIT1]", "[REF1]", "[REF2]", "[CIT2]"]


def test_mask_roundtrip_fixtures(fixtures):
    for ext in ("docx", "epub"):
        doc = parse(fixtures / f"chapter.{ext}")
        for s in doc.sections:
            prepared = prepare_section(s)
            for orig, new in zip(s.blocks, prepared.blocks, strict=True):
                if orig.text:
                    assert unmask(new.text, prepared.placeholders) == orig.text


def test_segment_abbreviations():
    s = split_sentences(
        "Many traits, e.g. eye colour, are inherited. See Fig. 3 now. Dr. Smith agreed."
    )
    assert s == [
        "Many traits, e.g. eye colour, are inherited.",
        "See Fig. 3 now.",
        "Dr. Smith agreed.",
    ]


def _section():
    return Section(
        id="sec-3",
        order=3,
        heading="Natural Selection",
        level=2,
        blocks=[
            Block(type="paragraph", text=" ".join(SECTIONS[0]["paragraphs"][:2])),
            Block(type="list", items=["Variation exists. It is heritable.", "Offspring vary."]),
            Block(type="equation", passthrough="E = mc^2"),
            Block(type="paragraph", text=SECTIONS[0]["paragraphs"][2]),
        ],
    )


def test_sentence_ids_stable_and_lists_segmented():
    a, b = prepare_section(_section()), prepare_section(_section())
    assert [s.id for s in a.sentences] == [s.id for s in b.sentences]
    assert a.sentences[0].id == "s-3-1"
    lst = a.blocks[1]
    assert len(lst.item_sentence_ids[0]) == 2 and len(lst.item_sentence_ids[1]) == 1
    assert a.blocks[2].sentence_ids == []
    ids = [s.id for s in a.sentences]
    assert ids == [f"s-3-{i}" for i in range(1, len(ids) + 1)]


def test_key_term_recall():
    hits = total = 0
    for s in SECTIONS:
        got = extract_key_terms(s["paragraphs"], [s["heading"]], s["emphasis"])
        h = sum(any(term_in_text(e, g) for g in got) for e in s["expected"])
        assert h / len(s["expected"]) >= 0.7, (s["heading"], got)
        hits, total = hits + h, total + len(s["expected"])
    assert hits / total >= 0.8


def test_term_lemma_match():
    assert term_in_text("traits", "Each trait is inherited.")
    assert term_in_text("Natural selection", "natural selection acts")
    assert not term_in_text("net force", "the force is net")


def test_batches_split_on_paragraphs():
    sec = prepare_section(_section())
    one = make_batches(sec, token_budget=10_000)
    assert len(one) == 1 and len(one[0].sentences) == len(sec.sentences)
    many = make_batches(sec, token_budget=20)
    assert len(many) == 3  # one per paragraph/list block
    flat = [s.id for b in many for s in b.sentences]
    assert flat == [s.id for s in sec.sentences]
    for b in many:
        assert all(term_in_text(t, b.text) for t in b.key_terms)


def test_readability():
    assert word_count("One two three [EQ1].") == 4
    assert flesch_reading_ease("The cat sat.") > flesch_reading_ease(
        "Notwithstanding considerable methodological heterogeneity, investigators determined."
    )


def test_prepare_document(fixtures):
    doc = prepare_document(parse(fixtures / "chapter.docx"))
    sec = doc.sections[0]
    assert "[CIT1]" in sec.sentences[0].text and sec.placeholders["[CIT1]"] == "(Darwin, 1859)"
    assert "[REF1]" in sec.sentences[1].text
    assert "natural selection" in [t.lower() for t in sec.key_terms]
