from nueoro.adapt import validate as v
from nueoro.models import (
    AidsOutput,
    FigurativePhrase,
    GlossaryEntry,
    Sentence,
    SentenceAdaptation,
    SentencesOutput,
)

SRC = [
    Sentence(id="s-1-1", text="Natural selection is the engine that drives evolution [CIT1]."),
    Sentence(id="s-1-2", text="About 25 species were studied in 1859, as shown in [REF1]."),
]
TERMS = ["natural selection", "evolution", "species"]


def _ad(sid, simplified, **kw):
    return SentenceAdaptation(id=sid, simplified=simplified, **kw)


GOOD = [
    _ad(
        "s-1-1",
        "Natural selection is the main cause of evolution [CIT1].",
        figurative=[FigurativePhrase(phrase="the engine that drives", literal="the main cause of")],
    ),
    _ad("s-1-2", "In 1859, scientists studied about 25 species. See [REF1]."),
]


def test_v1():
    assert v.v1_schema(None) == []
    assert v.v1_schema("sentences: field required")


def test_v2():
    assert v.v2_ids(SRC, GOOD) == []
    assert "Missing" in v.v2_ids(SRC, GOOD[:1])[0]
    assert "Unknown" in v.v2_ids(SRC, [*GOOD, _ad("s-9-9", "x")])[0]
    assert "Duplicated" in v.v2_ids(SRC, [*GOOD, GOOD[0]])[0]
    assert "order" in v.v2_ids(SRC, GOOD[::-1])[0]


def test_v3():
    ok = {a.id: a for a in GOOD}
    assert v.v3_key_terms(SRC, ok, TERMS) == {}
    bad = {**ok, "s-1-1": _ad("s-1-1", "Nature picks winners, which drives change [CIT1].")}
    fails = v.v3_key_terms(SRC, bad, TERMS)
    assert set(fails) == {"s-1-1"} and len(fails["s-1-1"]) == 2
    assert v.v3_section_terms("Species evolve.", ["species", "allele"]) == [
        "Key term 'allele' does not appear in the simplified text."
    ]


def test_v4():
    assert v.v4_numbers_placeholders(SRC[1], GOOD[1]) == []
    errs = v.v4_numbers_placeholders(SRC[1], _ad("s-1-2", "Scientists studied many species."))
    assert any("[REF1]" in e for e in errs) and any("25" in e for e in errs)
    assert any("1859" in e for e in errs)


def test_v5():
    long_plain = " ".join(["The cat sat on the mat."] * 20)
    long_hard = " ".join(
        [
            "Notwithstanding methodological heterogeneity, investigators "
            "systematically characterised physiological adaptations."
        ]
        * 10
    )
    assert v.v5_readability(long_hard, long_plain) == []
    assert v.v5_readability(long_plain, long_hard)
    assert v.v5_readability("Short.", "Notwithstanding heterogeneity.") == []  # < 100 words


def test_v6():
    assert v.v6_length(SRC[0], GOOD[0]) == []
    assert v.v6_length(SRC[0], _ad("s-1-1", "Selection."))


def test_v7():
    a, warns = v.v7_figurative(SRC[0], GOOD[0])
    assert warns == [] and len(a.figurative) == 1
    bad = GOOD[0].model_copy(
        update={
            "figurative": [
                FigurativePhrase(phrase="the engine that drives", literal="x"),
                FigurativePhrase(phrase="a rising tide", literal="y"),
            ]
        }
    )
    a, warns = v.v7_figurative(SRC[0], bad)
    assert [f.phrase for f in a.figurative] == ["the engine that drives"] and len(warns) == 1


def _aids(**kw):
    base = dict(
        preview="This section explains natural selection.",
        key_points=["One.", "Two.", "Three."],
        glossary=[GlossaryEntry(term=t, definition=f"{t} means x.") for t in TERMS],
    )
    return AidsOutput(**{**base, **kw})


def test_v8():
    assert v.v8_glossary(_aids(), TERMS) == []
    assert v.v8_glossary(_aids(glossary=[]), ["evolution"]) == [
        "Glossary is missing key term 'evolution'."
    ]


def test_v9():
    assert v.v9_markup("x", "Plain text, with 3 numbers.") == []
    for bad in ("**bold**", "<b>x</b>", "# Heading", "- item", "use `code`"):
        assert v.v9_markup("x", bad), bad


def test_aids_shape():
    assert v.aids_shape(_aids()) == []
    assert v.aids_shape(_aids(key_points=["a", "b"]))
    assert v.aids_shape(_aids(preview="One. Two. Three."))


def test_check_sentences_pass_and_fail():
    ok = v.check_sentences(SRC, SentencesOutput(sentences=GOOD), None, TERMS)
    assert ok.passed and ok.output is not None
    bad = v.check_sentences(
        SRC, SentencesOutput(sentences=[GOOD[0], _ad("s-1-2", "Some.")]), None, TERMS
    )
    assert not bad.passed and set(bad.by_sentence) == {"s-1-2"}
    fatal = v.check_sentences(SRC, None, "bad json", TERMS)
    assert fatal.fatal and not fatal.passed


def test_fallback_sentences():
    bad = v.check_sentences(
        SRC, SentencesOutput(sentences=[GOOD[0], _ad("s-1-2", "Some.")]), None, TERMS
    )
    out, flagged = v.fallback_sentences(SRC, bad)
    assert flagged == ["s-1-2"]
    assert out[0] == GOOD[0] and out[1].simplified == SRC[1].text
    fatal = v.check_sentences(SRC, None, "bad json", TERMS)
    out, flagged = v.fallback_sentences(SRC, fatal)
    assert flagged == ["s-1-1", "s-1-2"] and [o.simplified for o in out] == [s.text for s in SRC]


def test_fallback_aids():
    aids, flagged = v.fallback_aids(v.check_aids(_aids(), None, TERMS))
    assert aids is not None and not flagged
    aids, flagged = v.fallback_aids(v.check_aids(_aids(glossary=[]), None, TERMS))
    assert aids is not None and flagged
    aids, flagged = v.fallback_aids(v.check_aids(None, "bad", TERMS))
    assert aids is None and flagged
