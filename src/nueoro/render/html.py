"""Adaptation + profile → HTML (design §4.7; R9.4, R10, R11). Never calls the LLM.

The page carries both the adapted and the original text of every paragraph; CSS classes driven by
the profile decide what shows, so display changes need no server round trip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape

from nueoro.ingest.placeholders import unmask
from nueoro.models import Block, Profile, Section, SectionAdaptation, SentenceAdaptation
from nueoro.render.profiles import (
    BASE_DISPLAY,
    BASE_FEATURES,
    DEFAULT_PROFILE,
    PRESETS,
    body_classes,
    css_variables,
)

HERE = Path(__file__).parent
STATIC = HERE / "static"


@lru_cache(maxsize=1)
def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(HERE / "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env


# ---------------------------------------------------------------- table sanitising

_ALLOWED = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "colgroup", "col"}
_ALLOWED_ATTRS = {"colspan", "rowspan", "scope"}


class _Sanitizer(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in _ALLOWED:
            kept = "".join(f' {k}="{escape(v or "")}"' for k, v in attrs if k in _ALLOWED_ATTRS)
            self.out.append(f"<{tag}{kept}>")

    def handle_endtag(self, tag):
        if tag in _ALLOWED:
            self.out.append(f"</{tag}>")

    def handle_data(self, data):
        self.out.append(str(escape(data)))


def sanitize_table(html: str) -> Markup:
    s = _Sanitizer()
    s.feed(html)
    s.close()
    return Markup("".join(s.out))


# ---------------------------------------------------------------- view model


@dataclass
class SentenceView:
    id: str
    original: str
    adapted: SentenceAdaptation | None
    flagged: bool


@dataclass
class BlockView:
    type: str
    level: int | None = None
    text: str | None = None
    passthrough: str | Markup | None = None
    sentences: list[SentenceView] | None = None
    items: list[list[SentenceView]] | None = None


@dataclass
class SectionView:
    id: str
    heading: str
    level: int
    blocks: list[BlockView]
    adaptation: SectionAdaptation | None
    flagged_count: int


def _sentence_views(
    ids: list[str], section: Section, ad: SectionAdaptation | None
) -> list[SentenceView]:
    src = {s.id: s.text for s in section.sentences}
    adapted = {a.id: a for a in ad.sentences} if ad else {}
    flagged = set(ad.flagged_sentence_ids) if ad else set()
    return [
        SentenceView(
            id=i,
            original=unmask(src[i], section.placeholders),
            adapted=adapted.get(i),
            flagged=i in flagged or (ad is not None and i not in adapted),
        )
        for i in ids
    ]


def _block_view(b: Block, section: Section, ad: SectionAdaptation | None) -> BlockView:
    if b.type == "paragraph":
        return BlockView(type="paragraph", sentences=_sentence_views(b.sentence_ids, section, ad))
    if b.type == "list":
        return BlockView(
            type="list",
            items=[_sentence_views(ids, section, ad) for ids in (b.item_sentence_ids or [])],
        )
    if b.type == "heading":
        return BlockView(type="heading", level=min(6, (b.level or 3) + 1), text=b.text)
    if b.type == "table":
        return BlockView(type="table", passthrough=sanitize_table(b.passthrough or ""))
    return BlockView(type=b.type, passthrough=b.passthrough or "")


def section_view(section: Section, ad: SectionAdaptation | None) -> SectionView:
    blocks = [_block_view(b, section, ad) for b in section.blocks]
    return SectionView(
        id=section.id,
        heading=section.heading,
        level=section.level,
        blocks=blocks,
        adaptation=ad,
        flagged_count=len(ad.flagged_sentence_ids) if ad else 0,
    )


# ---------------------------------------------------------------- render


def client_config(profile: Profile) -> dict:
    return {
        "profile": profile.model_dump(),
        "presets": PRESETS,
        "base": {"features": BASE_FEATURES, "display": BASE_DISPLAY},
    }


def render_document(
    title: str,
    sections: list[Section],
    adaptations: dict[str, SectionAdaptation | None],
    profile: Profile | None = None,
    *,
    static_url: str = "/static",
    inline_assets: bool = False,
    document_id: str | None = None,
) -> str:
    profile = profile or DEFAULT_PROFILE
    views = [section_view(s, adaptations.get(s.id)) for s in sections]
    glossary = [
        (v.heading, v.adaptation.aids.glossary)
        for v in views
        if v.adaptation and v.adaptation.aids and v.adaptation.aids.glossary
    ]
    css = js = None
    if inline_assets:
        css = Markup(
            (STATIC / "reader.css")
            .read_text()
            .replace("url(fonts/", "url(" + static_url + "/fonts/")
        )
        js = Markup((STATIC / "reader.js").read_text())
    cfg = json.dumps(client_config(profile)).replace("</", "<\\/")
    return (
        _env()
        .get_template("reader.html.j2")
        .render(
            title=title,
            sections=views,
            glossary=glossary,
            profile=profile,
            body_classes=" ".join(body_classes(profile)),
            css_vars="; ".join(f"{k}: {v}" for k, v in css_variables(profile).items()),
            config_json=Markup(cfg),
            static_url=static_url,
            inline_css=css,
            inline_js=js,
            document_id=document_id,
            total_flagged=sum(v.flagged_count for v in views),
        )
    )
