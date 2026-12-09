import shutil

import pytest

from nueoro.ingest.parse import ParseError, parse


def _check_chapter(doc):
    assert doc.title == "Chapter 3: Evolution"
    headings = [s.heading for s in doc.sections]
    assert headings[:2] == ["3.1 Natural Selection", "3.2 How Speciation Happens"]
    assert all(s.level == 2 for s in doc.sections)
    first = doc.sections[0]
    para = next(b for b in first.blocks if b.type == "paragraph")
    assert para.text.startswith("Natural selection is the engine")
    assert "Natural selection" in para.emphasis
    assert any(b.type == "list" and len(b.items) == 2 for b in first.blocks)


@pytest.mark.parametrize("ext", ["docx", "epub"])
def test_parse_docx_epub(fixtures, ext):
    doc = parse(fixtures / f"chapter.{ext}")
    _check_chapter(doc)
    table = next(b for s in doc.sections for b in s.blocks if b.type == "table")
    assert "<table>" in table.passthrough and "Gene flow" in table.passthrough
    assert table.is_passthrough


@pytest.mark.slow
def test_parse_pdf(fixtures):
    doc = parse(fixtures / "chapter.pdf")
    assert doc.title == "Chapter 3: Evolution"
    assert "3.1 Natural Selection" in [s.heading for s in doc.sections]
    text = " ".join(b.text or "" for s in doc.sections for b in s.blocks)
    assert "engine that drives evolution" in text


def test_scanned_pdf_rejected(fixtures):
    with pytest.raises(ParseError, match="Scanned PDFs are not supported yet"):
        parse(fixtures / "scanned.pdf")


def test_oversized_rejected(fixtures):
    with pytest.raises(ParseError, match="limit is 0 MB"):
        parse(fixtures / "chapter.docx", max_mb=0)


def test_unsupported_format(fixtures):
    with pytest.raises(ParseError, match="Unsupported file format '.txt'"):
        parse(fixtures / "notes.txt")


def test_misnamed_pdf(fixtures, tmp_path):
    fake = tmp_path / "x.pdf"
    shutil.copy(fixtures / "notes.txt", fake)
    with pytest.raises(ParseError, match="not a PDF"):
        parse(fake)
