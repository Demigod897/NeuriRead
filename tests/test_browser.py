"""Accessibility (axe-core) and keyboard checks in a real browser (task 7.7, NFR-1).

Marked slow: needs Playwright's Chromium (`uv run playwright install chromium`).
"""

from pathlib import Path

import pytest

from nueoro.render.html import STATIC, render_document
from nueoro.render.profiles import build_profile
from tests.render_fixture import fixture_adaptation, fixture_section

pytestmark = pytest.mark.slow
AXE = Path(__file__).parent / "vendor" / "axe.min.js"
LONG = " ".join(f"Sentence number {i} explains natural selection." for i in range(1, 8))


@pytest.fixture(scope="module")
def browser():
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def _page(browser, tmp_path, presets, para=LONG):
    sec = fixture_section(1, para)
    html = render_document(
        "Evolution",
        [sec],
        {sec.id: fixture_adaptation(sec)},
        build_profile(presets),
        static_url=STATIC.resolve().as_uri(),
        inline_assets=True,
    )
    f = tmp_path / f"{'-'.join(presets)}.html"
    f.write_text(html)
    page = browser.new_page()
    page.goto(f.as_uri())
    return page


@pytest.mark.parametrize("presets", [["autism"], ["adhd"], ["dyslexia"], ["autism", "adhd"]])
def test_axe_no_violations(browser, tmp_path, presets):
    page = _page(browser, tmp_path, presets)
    page.add_script_tag(path=str(AXE))
    for open_settings in (False, True):
        if open_settings:
            page.click("#nr-settings-toggle")
        result = page.evaluate(
            "() => axe.run(document, {runOnly: {type: 'tag', values: "
            "['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']}})"
        )
        violations = [
            (v["id"], v["help"], [n["target"] for n in v["nodes"]][:3])
            for v in result["violations"]
        ]
        assert violations == [], violations
    page.close()


def test_keyboard_walkthrough(browser, tmp_path):
    page = _page(browser, tmp_path, ["autism"])
    body_has = lambda cls: page.evaluate(f"document.body.classList.contains('{cls}')")  # noqa: E731

    # Global toggle by keyboard.
    page.focus("#nr-global-toggle")
    page.keyboard.press("Enter")
    assert not body_has("f-simplified")
    assert page.get_attribute("#nr-global-toggle", "aria-pressed") == "false"
    page.keyboard.press("Space")
    assert body_has("f-simplified")

    # Per-paragraph toggle.
    page.focus(".nr-para-toggle")
    page.keyboard.press("Enter")
    assert page.is_visible(".nr-para .nr-original") and not page.is_visible(".nr-para .nr-adapted")
    assert page.get_attribute(".nr-para-toggle", "aria-pressed") == "true"

    # Glossary panel.
    assert page.is_visible("#nr-glossary")
    page.focus("#nr-glossary-toggle")
    page.keyboard.press("Enter")
    assert not page.is_visible("#nr-glossary")

    # Settings: open, change a feature with the keyboard, close with Escape.
    page.focus("#nr-settings-toggle")
    page.keyboard.press("Enter")
    assert page.is_visible("#nr-settings")
    page.focus("input[name='f:figurative_inline']")
    page.keyboard.press("Space")
    assert not body_has("f-figurative")
    assert not page.is_visible(".nr-fig")
    page.keyboard.press("Escape")
    assert not page.is_visible("#nr-settings")
    assert page.evaluate("document.activeElement.id") == "nr-settings-toggle"

    # Every control is reachable with Tab.
    seen = set()
    for _ in range(40):
        page.keyboard.press("Tab")
        seen.add(page.evaluate("document.activeElement.id || document.activeElement.className"))
    for control in (
        "nr-global-toggle",
        "nr-glossary-toggle",
        "nr-settings-toggle",
        "nr-tts-play",
        "nr-tts-next",
        "nr-tts-prev",
        "nr-tts-rate",
        "nr-para-toggle",
    ):
        assert control in seen, (control, seen)
    page.close()


def test_profile_saved_and_reapplied(browser, tmp_path):
    page = _page(browser, tmp_path, ["autism"])
    page.click("#nr-settings-toggle")
    page.check("input[name='preset'][value='dyslexia']")
    assert page.evaluate("document.body.classList.contains('f-ruler')")
    page.reload()
    assert page.evaluate("document.body.classList.contains('f-ruler')")
    assert "Atkinson" in page.evaluate("getComputedStyle(document.body).fontFamily")
    page.close()


def test_chunked_view(browser, tmp_path):
    page = _page(browser, tmp_path, ["adhd"])
    visible = page.evaluate(
        "Array.from(document.querySelectorAll('.nr-adapted .nr-unit'))"
        ".filter(e => e.offsetParent !== null).length"
    )
    assert visible == 3
    assert page.inner_text("#nr-chunk-label").startswith("Part 1 of ")
    page.click("#nr-chunk-next")
    assert page.inner_text("#nr-chunk-label").startswith("Part 2 of ")
    page.close()
