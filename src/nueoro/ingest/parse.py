"""File → Document (sections of ordered blocks). Design §4.1, R1.

Docling does the heavy lifting; this module maps its items onto our Block types, rebuilds the
heading hierarchy and splits sections. Text here is *unmasked*; masking happens in prepare.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from nueoro.models import Block, Document, Section

SUPPORTED = ("pdf", "docx", "epub")
MIN_CHARS_PER_PAGE = 20
_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")
_CHAPTER_HEADING = re.compile(r"^(chapter|part|unit)\s+\w+", re.I)


class ParseError(ValueError):
    """The upload cannot be parsed; the message is shown to the user."""


# ---------------------------------------------------------------- checks (R1.4, R1.5)


def detect_format(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    if ext not in SUPPORTED:
        raise ParseError(
            f"Unsupported file format '.{ext}'. Upload a PDF, DOCX or EPUB file."
            if ext
            else "File has no extension. Upload a PDF, DOCX or EPUB file."
        )
    head = path.read_bytes()[:8]
    if ext == "pdf" and not head.startswith(b"%PDF"):
        raise ParseError("The file is named .pdf but is not a PDF.")
    if ext in ("docx", "epub"):
        if not head.startswith(b"PK"):
            raise ParseError(f"The file is named .{ext} but is not a valid {ext.upper()} file.")
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if ext == "docx" and "word/document.xml" not in names:
                raise ParseError("The file is named .docx but is not a Word document.")
            epub_mime = z.read("mimetype").strip() if "mimetype" in names else None
            if ext == "epub" and epub_mime not in (None, b"application/epub+zip"):
                raise ParseError("The file is named .epub but is not an EPUB book.")
    return ext


def check_size(path: Path, max_mb: int) -> None:
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise ParseError(f"File is {size_mb:.1f} MB; the limit is {max_mb} MB.")


def pdf_has_text_layer(path: Path) -> bool:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        n = len(pdf)
        if n == 0:
            return False
        chars = 0
        for i in range(n):
            page = pdf[i]
            tp = page.get_textpage()
            chars += len(tp.get_text_range().strip())
            tp.close()
            page.close()
        return chars / n >= MIN_CHARS_PER_PAGE
    finally:
        pdf.close()


# ---------------------------------------------------------------- Docling


@lru_cache(maxsize=2)
def _converter(formula_enrichment: bool = False):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False  # scanned PDFs are rejected before conversion
    opts.do_formula_enrichment = formula_enrichment  # LaTeX for equations; slow on CPU
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


@dataclass
class _Raw:
    """A block before sectioning, with the Docling heading level when it is a heading."""

    block: Block
    raw_level: int | None = None
    is_title: bool = False
    emphasis: list[str] = field(default_factory=list)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _walk(doc: Any) -> tuple[str | None, list[_Raw]]:
    """Flatten a DoclingDocument into raw blocks, merging inline runs into paragraphs."""
    from docling_core.types.doc import (
        FormulaItem,
        ListItem,
        PictureItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
        TitleItem,
    )
    from docling_core.types.doc.labels import GroupLabel

    title: str | None = None
    out: list[_Raw] = []
    inline_parent: str | None = None
    list_parent: str | None = None

    def parent_of(item):
        return item.parent.resolve(doc) if item.parent is not None else None

    for item, _lvl in doc.iterate_items():
        if getattr(item, "content_layer", None) is not None and item.content_layer.value != "body":
            continue
        parent = parent_of(item)
        plabel = getattr(parent, "label", None)

        if isinstance(item, TitleItem):
            title = title or _norm(item.text)
            out.append(
                _Raw(Block(type="heading", text=_norm(item.text)), raw_level=0, is_title=True)
            )
            inline_parent = list_parent = None
        elif isinstance(item, SectionHeaderItem):
            out.append(_Raw(Block(type="heading", text=_norm(item.text)), raw_level=item.level))
            inline_parent = list_parent = None
        elif isinstance(item, FormulaItem):
            out.append(_Raw(Block(type="equation", passthrough=item.text or item.orig)))
            inline_parent = list_parent = None
        elif isinstance(item, TableItem):
            out.append(_Raw(Block(type="table", passthrough=item.export_to_html(doc))))
            inline_parent = list_parent = None
        elif isinstance(item, PictureItem):
            cap = _norm(item.caption_text(doc) or "") or "Figure"
            out.append(_Raw(Block(type="figure", passthrough=cap)))
            inline_parent = list_parent = None
        elif isinstance(item, ListItem):
            text = _norm(item.text)
            if not text:
                continue
            ref = parent.self_ref if parent is not None else None
            if out and out[-1].block.type == "list" and list_parent == ref:
                out[-1].block.items.append(text)
            else:
                out.append(_Raw(Block(type="list", items=[text])))
                list_parent = ref
            inline_parent = None
        elif isinstance(item, TextItem):
            text = item.text
            if not text.strip():
                continue
            fmt = getattr(item, "formatting", None)
            emph = [_norm(text)] if fmt is not None and (fmt.bold or fmt.italic) else []
            if plabel == GroupLabel.INLINE:
                ref = parent.self_ref
                if out and inline_parent == ref:
                    prev = out[-1].block
                    sep = "" if prev.text.endswith(" ") or text.startswith(" ") else " "
                    prev.text = prev.text + sep + text
                else:
                    out.append(_Raw(Block(type="paragraph", text=text)))
                    inline_parent = ref
                out[-1].emphasis.extend(emph)
            else:
                out.append(_Raw(Block(type="paragraph", text=_norm(text)), emphasis=emph))
                inline_parent = None
            list_parent = None
    for r in out:
        if r.block.text is not None:
            r.block.text = _norm(r.block.text)
    return title, out


def _heading_level(text: str, rank_level: int) -> int:
    """Numbering wins ("3.1" → 2, "3.1.2" → 3, "Chapter 3" → 1); else the Docling rank."""
    m = _NUMBERED_HEADING.match(text)
    if m:
        return max(1, len(m.group(1).split(".")))
    if _CHAPTER_HEADING.match(text):
        return 1
    return rank_level


def build_sections(
    title: str | None, raws: list[_Raw], fallback_title: str, heading_level: int = 2
) -> tuple[str, list[Section]]:
    """Normalise headings, drop tables of contents and split into sections (pure; tested)."""
    headings = [r for r in raws if r.block.type == "heading" and not r.is_title]
    if title is None and headings:
        # A first heading at the shallowest level that occurs only once is the document title.
        top = min(h.raw_level for h in headings)
        tops = [h for h in headings if h.raw_level == top]
        unique_top = len(tops) == 1 and headings[0] is tops[0]
        chapter_like = bool(_CHAPTER_HEADING.match(headings[0].block.text))
        if (unique_top or chapter_like) and len(headings) > 1:
            title = headings[0].block.text
            headings[0].is_title = True
    title = title or fallback_title
    tnorm = title.lower()

    heading_texts = {h.block.text.lower() for h in headings} | {tnorm}
    body: list[_Raw] = []
    for r in raws:
        if r.is_title or (r.block.type == "heading" and r.block.text.lower() == tnorm):
            continue
        # A list whose items are all heading texts is a table of contents (e.g. EPUB nav).
        if r.block.type == "list" and all(i.lower() in heading_texts for i in r.block.items):
            continue
        body.append(r)

    levels = sorted({r.raw_level for r in body if r.block.type == "heading"})
    rank = {lv: i + 2 for i, lv in enumerate(levels)}  # title is level 1

    sections: list[Section] = []
    cur: Section | None = None

    def start(heading: str, level: int) -> Section:
        s = Section(
            id=f"sec-{len(sections) + 1}",
            order=len(sections) + 1,
            heading=heading,
            level=level,
            blocks=[],
        )
        sections.append(s)
        return s

    for r in body:
        b = r.block
        if b.type == "heading":
            lvl = _heading_level(b.text, rank[r.raw_level])
            if lvl <= heading_level or cur is None:
                cur = start(b.text, lvl)
                continue
            b = Block(type="heading", text=b.text, level=lvl)
        if cur is None:
            cur = start(title, 1)
        b.emphasis = list(dict.fromkeys(r.emphasis))
        cur.blocks.append(b)
    return title, [s for s in sections if s.blocks]


def parse(
    path: str | Path, *, max_mb: int = 50, heading_level: int = 2, formula_enrichment: bool = False
) -> Document:
    path = Path(path)
    if not path.exists():
        raise ParseError(f"File not found: {path.name}")
    fmt = detect_format(path)
    check_size(path, max_mb)
    if fmt == "pdf" and not pdf_has_text_layer(path):
        raise ParseError(
            "This PDF has no text layer (it looks scanned). Scanned PDFs are not supported yet."
        )
    try:
        result = _converter(formula_enrichment).convert(str(path))
    except Exception as e:  # Docling raises many types; give the user a summary.
        raise ParseError(f"Could not parse the file: {str(e).splitlines()[0][:200]}") from e
    title, raws = _walk(result.document)
    title, sections = build_sections(title, raws, path.stem, heading_level)
    if not sections:
        raise ParseError("No text found in the document.")
    return Document(title=title, format=fmt, sections=sections)
