"""Generate the parser fixtures. Run: uv run python tests/fixtures/make_fixtures.py"""

from pathlib import Path

HERE = Path(__file__).parent
TITLE = "Chapter 3: Evolution"
SECTIONS = [
    (
        "3.1 Natural Selection",
        [
            "Natural selection is the engine that drives evolution; over time, the fittest "
            "survive and pass on their traits (Darwin, 1859).",
            "Individuals in a population vary in their heritable traits, and this variation "
            "is the raw material on which selection acts, as shown in Figure 3.2.",
        ],
        ["Variation exists within populations.", "More offspring are produced than can survive."],
    ),
    (
        "3.2 How Speciation Happens",
        [
            "Speciation is the process by which one species splits into two. First, a "
            "population becomes geographically isolated. Next, the separated populations "
            "accumulate different mutations. Finally, they can no longer interbreed.",
        ],
        [],
    ),
]
TABLE = [["Mechanism", "Effect"], ["Mutation", "New alleles"], ["Gene flow", "Mixes alleles"]]


def make_docx() -> None:
    from docx import Document

    d = Document()
    d.add_heading(TITLE, level=1)
    for heading, paras, items in SECTIONS:
        d.add_heading(heading, level=2)
        for p in paras:
            para = d.add_paragraph()
            first, _, rest = p.partition(" is ")
            para.add_run(first).bold = True
            para.add_run(" is " + rest)
        for it in items:
            d.add_paragraph(it, style="List Bullet")
    t = d.add_table(rows=len(TABLE), cols=2)
    for r, row in enumerate(TABLE):
        for c, cell in enumerate(row):
            t.cell(r, c).text = cell
    d.save(HERE / "chapter.docx")


def make_pdf() -> None:
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import ListFlowable, Paragraph, SimpleDocTemplate, Table

    ss = getSampleStyleSheet()
    story = [Paragraph(TITLE, ss["Title"])]
    for heading, paras, items in SECTIONS:
        story.append(Paragraph(heading, ss["Heading2"]))
        for p in paras:
            first, _, rest = p.partition(" is ")
            story.append(Paragraph(f"<b>{first}</b> is {rest}", ss["BodyText"]))
        if items:
            story.append(
                ListFlowable([Paragraph(i, ss["BodyText"]) for i in items], bulletType="bullet")
            )
    story.append(Table(TABLE))
    SimpleDocTemplate(str(HERE / "chapter.pdf")).build(story)


def make_scanned_pdf() -> None:
    """A PDF with only an image and no text layer."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(HERE / "scanned.pdf"), pagesize=A4)
    for _ in range(2):
        c.setFillGray(0.5)
        c.rect(50, 50, 400, 600, fill=1)
        c.showPage()
    c.save()


def make_epub() -> None:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("nueoro-fixture")
    book.set_title(TITLE)
    book.set_language("en")
    body = f"<h1>{TITLE}</h1>"
    for heading, paras, items in SECTIONS:
        body += f"<h2>{heading}</h2>"
        for p in paras:
            first, _, rest = p.partition(" is ")
            body += f"<p><b>{first}</b> is {rest}</p>"
        if items:
            body += "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"
    body += (
        "<table>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in TABLE)
        + "</table>"
    )
    ch = epub.EpubHtml(title=TITLE, file_name="ch3.xhtml", lang="en")
    ch.content = f"<html><body>{body}</body></html>"
    book.add_item(ch)
    book.toc = (ch,)
    book.spine = ["nav", ch]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(HERE / "chapter.epub"), book)


if __name__ == "__main__":
    make_docx()
    make_pdf()
    make_scanned_pdf()
    make_epub()
    (HERE / "notes.txt").write_text("not a supported format\n")
