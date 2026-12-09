"""All pydantic models (design §5).

LLM output models (`SentencesOutput`, `AidsOutput`) double as the JSON Schema sent to the
provider. Length limits live in Python validators, not in the schema, because some providers'
structured-output modes do not support them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1"

BlockType = Literal["heading", "paragraph", "list", "equation", "table", "figure"]
PresetName = Literal["autism", "adhd", "dyslexia"]


class Block(BaseModel):
    type: BlockType
    text: str | None = None  # paragraph/heading text (masked)
    level: int | None = None  # sub-heading level inside a section
    items: list[str] | None = None  # list items (masked)
    passthrough: str | None = None  # LaTeX, table HTML or figure ref
    emphasis: list[str] = []  # bold/italic spans from the source, used for key terms
    sentence_ids: list[str] = []
    # For lists: sentence IDs per item, so each item can be rendered separately.
    item_sentence_ids: list[list[str]] | None = None

    @property
    def is_passthrough(self) -> bool:
        return self.type in ("equation", "table", "figure")


class Sentence(BaseModel):
    id: str
    text: str  # masked


class Section(BaseModel):
    id: str
    order: int
    heading: str
    level: int
    blocks: list[Block]
    sentences: list[Sentence] = []
    key_terms: list[str] = []
    placeholders: dict[str, str] = {}  # "[EQ1]" -> original

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)


class Document(BaseModel):
    title: str
    format: Literal["pdf", "docx", "epub"]
    sections: list[Section]


# ---- LLM output: sentences prompt ----
class FigurativePhrase(BaseModel):
    phrase: str = Field(description="Copied verbatim from the source sentence")
    literal: str = Field(description="Plain literal meaning of the phrase")


class SentenceAdaptation(BaseModel):
    id: str
    simplified: str = Field(description="Simplified version; may contain several sentences")
    figurative: list[FigurativePhrase] = []
    implicit: str | None = Field(default=None, description="Implied meaning, or null")


class SentencesOutput(BaseModel):
    sentences: list[SentenceAdaptation]


# ---- LLM output: aids prompt ----
class GlossaryEntry(BaseModel):
    term: str
    definition: str


class AidsOutput(BaseModel):
    preview: str = Field(description="At most 2 sentences on what the section covers")
    key_points: list[str] = Field(description="3 to 7 key points")
    glossary: list[GlossaryEntry]
    steps: list[str] | None = Field(default=None, description="Ordered steps, or null")


# ---- stored ----
class ValidationResult(BaseModel):
    passed: bool
    errors: list[str] = []
    warnings: list[str] = []
    attempts: int = 0


class SectionAdaptation(BaseModel):
    section_id: str
    sentences: list[SentenceAdaptation]
    aids: AidsOutput | None  # None when the aids call failed every attempt
    model: str
    prompt_versions: dict[str, str]  # {"sentences": "v1", "aids": "v1"}
    schema_version: str = SCHEMA_VERSION
    validation: ValidationResult
    flagged_sentence_ids: list[str] = []

    @property
    def flagged(self) -> bool:
        return bool(self.flagged_sentence_ids) or not self.validation.passed


class Profile(BaseModel):
    presets: list[PresetName]
    features: dict[str, bool | int]  # flags from the table in design §4.7 (int: chunk size)
    display: dict[str, str | float]  # CSS variable values
