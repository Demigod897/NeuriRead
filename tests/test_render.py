import time

import pytest

from nueoro.render.html import render_document, sanitize_table
from nueoro.render.profiles import build_profile, css_variables
from tests.render_fixture import fixture_adaptation, fixture_section


def test_presets():
    a = build_profile(["autism"])
    assert a.features["figurative_inline"] and a.features["implicit_inline"]
    assert a.features["low_sensory"] and a.features["glossary_open"]
    assert a.features["chunk_size"] == 0
    h = build_profile(["adhd"])
    assert h.features["chunk_size"] == 3 and h.features["focus_mode"]
    assert not h.features["figurative_inline"] and h.display["measure"] == 65
    d = build_profile(["dyslexia"])
    assert d.display["font"] == "atkinson" and d.display["line_height"] == 1.8
    assert d.display["font_size"] == 1.2 and d.display["letter_spacing"] == 0.12
    assert d.features["reading_ruler"] and d.features["tts_prominent"]


def test_combined_presets_union():
    p = build_profile(["autism", "adhd"])
    assert p.features["figurative_inline"] and p.features["focus_mode"]
    assert p.features["chunk_size"] == 3 and p.features["preview"]
    assert p.display["measure"] == 65
    all3 = build_profile(["autism", "adhd", "dyslexia"])
    assert all3.display["measure"] == 60 and all3.display["line_height"] == 1.8
    assert all3.display["font_size"] == 1.2  # numeric settings take the larger value


def test_overrides():
    p = build_profile(["autism"], features={"figurative_inline": False}, display={"font_size": 1.3})
    assert not p.features["figurative_inline"] and p.features["implicit_inline"]
    assert p.display["font_size"] == 1.3
    assert css_variables(p)["--size"] == "1.3rem"


def test_sanitize_table():
    out = sanitize_table('<table onclick="x()"><tr><td>A<script>bad()</script></td></tr></table>')
    assert out == "<table><tr><td>Abad()</td></tr></table>"


def _render(preset, inline=True):
    sec = fixture_section()
    return render_document(
        "Evolution",
        [sec],
        {sec.id: fixture_adaptation(sec)},
        build_profile([preset]),
        inline_assets=inline,
    )


@pytest.mark.parametrize("preset", ["autism", "adhd", "dyslexia"])
def test_snapshot_per_preset(preset, snapshot):
    assert _render(preset, inline=False) == snapshot


def test_render_content():
    html = _render("autism")
    assert 'data-sid="s-1-1"' in html
    assert "(Darwin, 1859)" in html and "[CIT1]" not in html  # original is unmasked
    assert "Literal meaning:" in html and "the engine that drives" in html
    assert "Implied:" in html
    assert "Not adapted: shown as in the original." in html  # flagged sentence
    assert "<ol><li>Populations become isolated.</li>" in html  # steps as numbered list
    assert "What this section covers" in html and "Key points" in html
    assert "<script>bad()" not in html and "onclick" not in html
    assert 'class="f-simplified' in html and "theme-low-sensory" in html


def test_unadapted_section_renders_original():
    sec = fixture_section()
    html = render_document("E", [sec], {}, build_profile(["adhd"]), inline_assets=True)
    assert "Not adapted" not in html and "Natural selection is the engine" in html


def test_render_performance():
    para = " ".join(["Natural selection acts on heritable variation in every population."] * 12)
    secs = [fixture_section(1, para)]
    # About 2,000 words in one section: 18 paragraphs of ~110 words.
    from nueoro.models import Block

    sec = secs[0].model_copy(update={"blocks": [Block(type="paragraph", text=para)] * 18})
    from nueoro.ingest.prepare import prepare_section

    sec = prepare_section(sec)
    words = sum(len(s.text.split()) for s in sec.sentences)
    assert 1800 <= words <= 2200
    ad = fixture_adaptation(sec)
    render_document("E", [sec], {sec.id: ad}, build_profile(["autism"]))  # warm templates
    t = time.perf_counter()
    render_document("E", [sec], {sec.id: ad}, build_profile(["autism"]))
    assert (time.perf_counter() - t) < 0.3
