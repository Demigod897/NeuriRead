"""A prepared section with a hand-made adaptation, for render tests."""

from nueoro.ingest.prepare import prepare_section
from nueoro.models import (
    AidsOutput,
    Block,
    FigurativePhrase,
    GlossaryEntry,
    Section,
    SectionAdaptation,
    SentenceAdaptation,
    ValidationResult,
)

PARA = (
    "Natural selection is the engine that drives evolution (Darwin, 1859). "
    "Speciation happens when populations become isolated."
)


def fixture_section(order: int = 1, para: str = PARA) -> Section:
    return prepare_section(
        Section(
            id=f"sec-{order}",
            order=order,
            heading="3.1 Natural Selection",
            level=2,
            blocks=[
                Block(type="paragraph", text=para),
                Block(type="list", items=["Variation exists.", "Offspring compete."]),
                Block(type="equation", passthrough="p + q = 1"),
                Block(
                    type="table",
                    passthrough=(
                        '<table onclick="x()"><tr><td>A<script>bad()</script></td></tr></table>'
                    ),
                ),
                Block(type="figure", passthrough="Figure 3.2: Finch beaks"),
            ],
        )
    )


def fixture_adaptation(section: Section) -> SectionAdaptation:
    s = section.sentences
    sents = [
        SentenceAdaptation(
            id=s[0].id,
            simplified="Natural selection is the main cause of evolution (Darwin, 1859).",
            figurative=[
                FigurativePhrase(phrase="the engine that drives", literal="the main cause of")
            ],
            implicit="Evolution would not happen in the same way without natural selection.",
        ),
        SentenceAdaptation(id=s[1].id, simplified=s[1].text),
    ] + [SentenceAdaptation(id=x.id, simplified=x.text) for x in s[2:]]
    return SectionAdaptation(
        section_id=section.id,
        sentences=sents,
        aids=AidsOutput(
            preview="This section explains natural selection.",
            key_points=[
                "Natural selection causes evolution.",
                "Variation exists.",
                "Populations can split.",
            ],
            glossary=[GlossaryEntry(term="natural selection", definition="A process.")],
            steps=["Populations become isolated.", "They change separately."],
        ),
        model="fake-model",
        prompt_versions={"sentences": "v1", "aids": "v1"},
        validation=ValidationResult(passed=False, errors=["x"], attempts=3),
        flagged_sentence_ids=[s[1].id],
    )
