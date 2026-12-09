# Design: Neurodivergent Textbook Adaptation (MVP)

References: [requirements.md](requirements.md). Requirement numbers appear as `R8.3` (Requirement 8, criterion 3).

## 1. Overview

The core rule: **the LLM writes content as data; Python decides everything about how it is shown.**

```
 upload ──► INGEST ──► PREPARE ──► ADAPT (LLM) ──► VALIDATE ──► STORE ──► RENDER
           (Python)    (Python)    JSON only      (Python)     (SQLite)   (Python + JS)
                                       ▲              │
                                       └── retry ─────┘ (max 2, errors fed back)
```

- Ingest, prepare, validate, store and render are deterministic and run offline.
- The LLM is called once per section batch (or once per cached key, ever). It returns JSON that matches a pydantic schema.
- Rendering reads the stored JSON and the reader's profile. It never calls the LLM (R9.4), so changing presets or fonts is instant and free.

## 2. Technology choices

| Concern | Choice | Reason |
|---|---|---|
| Language | Python 3.12 | NLP ecosystem; one language for the backend. |
| Package management | uv | Fast, lockfile, simple. |
| Web API | FastAPI | Typed, async, pydantic-native. |
| Data models and LLM schema | pydantic v2 | One definition gives validation and JSON Schema for the LLM. |
| Document parsing | Docling (fallback: Marker for PDF) | Keeps heading hierarchy, tables and equations; handles PDF, DOCX and EPUB-as-HTML. |
| Sentence splitting and term extraction | spaCy (`en_core_web_sm`) | Deterministic, fast, offline. |
| Readability | textstat | Standard formulas (Flesch Reading Ease, FKGL). |
| Storage and cache | SQLite (stdlib `sqlite3`, WAL mode) | Single file, no infrastructure (NFR-5). |
| HTML rendering | Jinja2 + CSS custom properties | Profile settings map straight to CSS variables. |
| Reader interactivity | Vanilla JS (no framework) | Toggles, chunking, focus mode, ruler, TTS. Small and auditable. |
| Text-to-speech | Browser Web Speech API | Free, offline, has word and sentence boundary events. |
| HTTP client | httpx | Async; used by provider adapters. |
| Tests | pytest, pytest-asyncio, syrupy (snapshots) | Offline tests with a fake provider (NFR-4). |
| Lint and format | ruff | One tool. |

## 3. Project layout

```
nueoro/
├── pyproject.toml
├── .env.example                 # LLM_PROVIDER, LLM_MODEL, API keys
├── specs/                       # this spec
├── src/nueoro/
│   ├── config.py                # settings from env (pydantic-settings)
│   ├── models.py                # all pydantic models (section 5)
│   ├── ingest/
│   │   ├── parse.py             # file → Document (sections, blocks)
│   │   └── placeholders.py      # mask / unmask math, citations, refs
│   ├── nlp/
│   │   ├── segment.py           # sentences with stable IDs
│   │   ├── terms.py             # key-term extraction
│   │   └── readability.py
│   ├── llm/
│   │   ├── client.py            # LLMClient protocol + factory
│   │   ├── providers/           # one adapter per provider; fake.py for tests
│   │   └── prompts/             # versioned prompt files: sentences.v1.md, aids.v1.md
│   ├── adapt/
│   │   ├── pipeline.py          # orchestrates a document; batching; concurrency; resume
│   │   └── validate.py          # fidelity checks (section 7)
│   ├── store/
│   │   └── db.py                # SQLite schema, cache lookups
│   ├── render/
│   │   ├── profiles.py          # presets → feature flags + display settings
│   │   ├── html.py              # adaptation + profile → HTML
│   │   ├── templates/           # Jinja2
│   │   └── static/              # reader.css, reader.js
│   ├── api/app.py               # FastAPI routes
│   ├── cli.py                   # nueoro ingest|adapt|render|eval
│   └── eval/                    # evaluation harness (section 10)
├── eval_data/                   # evaluation sections + expected key terms
└── tests/
```

## 4. Components

### 4.1 Ingest (`ingest/parse.py`) — R1

- `parse(path) -> Document`. Detects format by extension and magic bytes.
- Uses Docling to get a structured document, then maps its items to our `Block` types: heading, paragraph, list, equation, table, figure.
- A new `Section` starts at each heading at or above a configured level (default: level 2). Text before the first heading goes in a section titled with the document title.
- Equations are kept as LaTeX; tables as HTML; figures as image file plus caption. These are `passthrough` blocks: rendered as they are, never sent to the LLM (R1.3).
- Rejects files over 50 MB, unknown formats, and PDFs with no text layer (detected as fewer than 20 characters of text per page on average) (R1.4, R1.5).

### 4.2 Prepare (`ingest/placeholders.py`, `nlp/`) — R2

1. **Mask placeholders** in paragraph and list text: inline math → `[EQ1]`, citations such as `(Smith, 2019)` or `[12]` → `[CIT1]`, references such as "Figure 3.2" or "Equation 4" → `[REF1]`. The mapping is stored per section and restored after adaptation (R2.2).
2. **Segment** with spaCy into sentences. ID format: `s-{section_order}-{n}` (R2.1). IDs are stable for the same input text.
3. **Extract key terms** (R2.3): noun chunks and named entities, filtered by stop-list, ranked by in-section frequency and boosted when the source marked them bold or italic or when they appear in a heading. Keep the top terms up to a limit (default 15). Output is a list of strings in source casing.
4. **Batch** (R2.4): if a section's sentences exceed the token budget (default 3,000 input tokens), split on paragraph boundaries. Key terms are computed per section, and each batch receives only the terms that occur in its own text.

### 4.3 LLM client (`llm/`) — R7

```python
class LLMClient(Protocol):
    async def complete_json(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
    ) -> LLMResult: ...   # LLMResult: parsed model, raw text, tokens in/out, latency, model name
```

- One adapter per provider in `llm/providers/`. The adapter uses the provider's native structured-output or tool-calling feature with `schema.model_json_schema()`. If a provider lacks it, the adapter asks for JSON in the prompt and parses it.
- `providers/fake.py` returns recorded responses keyed by request hash, so tests run offline (NFR-4).
- Provider and model come from configuration (`LLM_PROVIDER`, `LLM_MODEL`). Choosing the first real provider is open question 1 in the requirements.
- **Model-agnostic (2026-12-08):** two real adapters: `anthropic` (native SDK) and `openai_compat` (httpx, any OpenAI-compatible Chat Completions endpoint: OpenAI, Gemini, DeepSeek, OpenRouter, Together, vLLM, Ollama). The latter has three JSON modes (`json_schema`, `json_object`, `prompt`) for servers with different structured-output support, its own transport retries, and tolerant JSON extraction. The self-hosted fine-tuned model (stage 4 of the plan) plugs in through `openai_compat` with no code change.
- **Provisional decision (2026-12-07):** the first adapter is Anthropic, `claude-opus-5-5`, effort `low`, through the official `anthropic` SDK (not raw httpx) with native structured outputs (`output_config.format`, a strict schema generated from the pydantic models with length limits removed and checked in Python) and server-side refusal fallbacks. Reasons are in `reports/LLM selection for NeuriRead.md`: the only shortlisted provider with an under-18 path without parental consent, top-tier quality, constrained decoding. Task 4.3 (hand comparison of 2–3 candidates on 3 sections) is still to run; GPT-6.2 Sol should win if it matches Opus on the fidelity checks.
- Retries for transport errors (timeouts, rate limits) are inside the adapter, with exponential backoff. They are separate from validation retries (section 7).

### 4.4 Prompts (`llm/prompts/`) — R4, R5, R6, R7.4

Two prompts per section batch. Each file has a version in its name; the version is stored with the adaptation.

**`sentences.vN.md`** — sentence-level work. Input: a JSON list of `{id, text}` and the key-term list. For each sentence it returns the simplified version, the figurative phrases with literal equivalents, and the implicit meaning or null. Rules stated in the prompt:

- Return every ID exactly once, in order.
- Keep every key term, number and placeholder (`[EQ1]` and so on) exactly as written.
- Never replace a key term with a synonym; you may add a short plain explanation after it.
- You may split one sentence into several. If the sentence is already plain, return it unchanged.
- Figurative phrases must be copied verbatim from the sentence.
- Implicit meaning: only what a typical reader in this subject would infer; null if nothing is implied.
- Output data only: no Markdown, HTML or styling.

**`aids.vN.md`** — section-level work. Input: the section heading, its full text (masked) and the key terms. Returns the preview, key points, glossary and steps (or null). Rules: the glossary covers every key term given; definitions follow how this section uses the term; steps only if the section describes an ordered process.

The two calls for a batch run concurrently. Keeping them separate keeps each prompt short and lets each be validated and retried on its own.

**Retry prompt:** the same request, plus a "Your previous answer failed these checks:" list of validator messages. The full previous answer is not sent back, to save tokens.

### 4.5 Adapt pipeline (`adapt/pipeline.py`) — R8, R9, NFR-2, NFR-3

```
for each section (concurrency limit, default 4):
    key = hash(section_text, prompt_versions, schema_version, model)
    if cache has key: reuse; continue                         # R9.3
    for each batch:
        run sentences + aids calls concurrently
        validate; on failure retry up to 2 times with errors   # R8.7
    unmask placeholders
    merge batches → SectionAdaptation
    if still failing: flagged = true; failing sentences fall back to original  # R8.8
    store adaptation + validation record + call logs
```

- The document's status (`parsed → adapting → done | done_with_flags | failed`) and per-section status are stored, so a restart skips finished sections (NFR-3).
- Every field is generated regardless of the requesting profile (R9.1). A section is adapted once and shared by every profile.

### 4.6 Store (`store/db.py`) — R9, R13, R14

SQLite tables:

| Table | Key columns |
|---|---|
| `documents` | id, title, filename, format, status, created_at, training_opt_in (default false) |
| `sections` | id, document_id, order, heading, level, blocks_json, key_terms_json, placeholders_json, text_hash |
| `adaptations` | cache_key (PK), section_text_hash, model, prompt_versions, schema_version, payload_json, validation_json, flagged, created_at |
| `section_adaptations` | section_id → cache_key |
| `llm_calls` | id, document_id, section_id, kind (sentences or aids), model, prompt_version, attempt, tokens_in, tokens_out, latency_ms, passed, errors_json, created_at |

- Uploaded files go in `data/uploads/{document_id}/`. Deleting a document removes the folder and its rows (R13.2). A cached adaptation is deleted only when no other section refers to it.
- API keys come only from the environment, and the logger filters them (R13.4).

### 4.7 Render (`render/`) — R3, R10, R11, R12

**Profiles** (`profiles.py`). A profile has feature flags and display settings. Presets are named starting points; combining presets takes the union of flags and, for numeric display settings, the larger value (R3.2).

| Feature or setting | Autism | ADHD | Dyslexia | Evidence |
|---|---|---|---|---|
| Show simplified sentences | on | on | on | **None** for ADHD; mixed for dyslexia [D9]; no autistic-reader study of LLM-simplified academic text |
| Inline literal meanings for figurative language | **on** | off | off | Plausible: literal interpretation of figurative language in autism is well described; no reading-outcome study of this feature |
| Inline implicit-meaning notes | **on** | off | off | Plausible (inference difficulty in autism); untested as a feature |
| Section preview at top | **on** | **on** | off | Some: advance and graphic organisers, modest effects, including for students with learning disabilities [G1, G2] |
| Key points at end | on | **on** | on | Some: general summarisation research; not condition-specific |
| Glossary panel | open | closed | closed | Plausible; not condition-specific |
| Steps as numbered list | on | on | on | Guideline (plain-language and easy-to-read guidance) |
| Chunked view | off | **on (3 sentences)** | off | Some: segmenting principle for learners in general [G3]; **3 is our own choice**, nothing ADHD-specific |
| Focus mode | off | **on** | off | Plausible: indirect evidence that visual clutter harms attention [G4]; no ADHD reading study |
| Reading ruler | off | off | **on** | **None** found; common in reading tools; keep optional |
| Low-sensory theme | **on** | off | off | Plausible (sensory sensitivity in autism); untested as a feature |
| Font | system sans | system sans | **Atkinson Hyperlegible** | Plain sans-serif, roman fonts read better [D3]; Verdana and Arial were tested, Atkinson was not (designed for low vision); "dyslexia fonts" show no benefit [D4] |
| Font size | 1.0rem | 1.0rem | **1.2rem** | **Study:** larger text improved reading for dyslexic readers [D2] |
| Letter / word spacing | normal | normal | **+0.12em / +0.15em** | **Study:** extra letter spacing improved speed and accuracy in dyslexic children [D1] (about 0.15–0.2em tested); replications mixed |
| Line height | 1.6 | 1.6 | **1.8** | Guideline [D6]; line spacing showed no significant effect in [D2] |
| Max line length | 70ch | 65ch | **60ch** | Guideline [D6]; short lines helped some dyslexic readers [D7] |
| Background | white | white | **cream** | Guideline [D6]; warm tints read better than cool ones [D5], so cream and peach are listed first; coloured overlays have weak evidence |
| Text-to-speech controls | shown | shown | **shown, prominent** | **Meta-analysis:** small-to-moderate comprehension gains for students with reading disabilities [D8] |

These defaults are a starting hypothesis, to be checked with readers (requirements, open question 4). The evidence column is a summary written from memory of the literature on 2026-12-09; **verify each source before citing it externally**. Where it says "plausible" or "none", the setting stays on only until the pilot (Stage 2) measures it.

Sources referred to above:

- [D1] Zorzi et al. (2012), "Extra-large letter spacing improves reading in dyslexia", *PNAS*.
- [D2] Rello, Pielot & Marcos (2016), font size and line spacing for readers with dyslexia, CHI.
- [D3] Rello & Baeza-Yates (2013), "Good fonts for dyslexia", ASSETS.
- [D4] Wery & Diliberto (2017), and Kuster et al. (2018): dyslexia-specific fonts gave no reading benefit.
- [D5] Rello & Bigham (2017), "Good background colors for readers", ASSETS.
- [D6] British Dyslexia Association, Dyslexia Style Guide.
- [D7] Schneps et al. (2013), short lines on e-readers and reading in dyslexia, *PLOS ONE*.
- [D8] Wood, Moxley, Tighe & Wagner (2018), meta-analysis of text-to-speech and read-aloud for students with reading disabilities, *Journal of Learning Disabilities*.
- [D9] LLM-based adaptation for dyslexic readers: LARF (CHI EA 2025) and DFT-GEN (2026) favour changes that keep the original content; see `research_notes/LLM selection for NeuriRead/research_evidence_and_evals.md`.
- [G1] Ausubel's advance organisers; later meta-analyses report modest effects.
- [G2] Dexter & Hughes (2011), meta-analysis of graphic organisers for students with learning disabilities.
- [G3] Mayer, segmenting principle (multimedia learning).
- [G4] Fisher, Godwin & Seltman (2014), visual environment and attention in young children, *Psychological Science*.

**HTML** (`html.py`, `templates/`). The renderer walks the section's blocks. For each paragraph it emits both the adapted and the original sentences, with `data-sid` attributes; CSS shows one or the other (R11.1, R11.2). Flagged sentences get a visible marker and a short note (R11.3). Notes for figurative language and implicit meaning are rendered as inline `<span>` elements that the profile shows or hides. Passthrough blocks are rendered as they are.

The page sets CSS custom properties from the profile (`--font`, `--size`, `--letter-spacing`, `--word-spacing`, `--line-height`, `--measure`, `--bg`), so display changes in the browser only update variables and flags, with no server round trip (R3.5). The default profile is rendered on the server; `reader.js` then applies the reader's saved profile from `localStorage` (R3.4).

**Reader JS** (`static/reader.js`): toggles; settings panel; chunked view with progress bar (R10.3); focus mode (R10.4); reading ruler (R10.5); TTS through `speechSynthesis`, one utterance per sentence so the current one can be highlighted, with play, pause, skip and rate controls (R12).

**Accessibility (NFR-1):** semantic HTML, every toggle a real `<button>` with `aria-pressed`, visible focus outlines, all features usable by keyboard, `prefers-reduced-motion` honoured, colour contrast at least 4.5:1 in every theme.

### 4.8 API (`api/app.py`)

| Method and path | Purpose | Requirement |
|---|---|---|
| `POST /documents` | Upload and parse; returns sections count and cost estimate | R1 |
| `GET /documents/{id}` | Status, progress, flagged count, actual cost | R14.3 |
| `POST /documents/{id}/adapt` | Start adaptation as a background task | R8, R9 |
| `GET /documents/{id}/read` | Reader page (HTML) | R10–R12 |
| `GET /documents/{id}/sections/{sid}` | Adaptation JSON for one section | R7 |
| `DELETE /documents/{id}` | Delete everything for the document | R13.2 |

Background work uses an in-process task queue (an asyncio task with a semaphore). That is enough for one machine (NFR-5); it can be replaced by a job queue later.

### 4.9 CLI (`cli.py`)

`nueoro ingest FILE`, `nueoro adapt DOC_ID`, `nueoro render DOC_ID --preset autism -o out.html`, `nueoro eval [--provider fake]`. The CLI shares the code the API uses, for development and evaluation runs.

## 5. Data models (pydantic)

```python
class Block(BaseModel):
    type: Literal["heading", "paragraph", "list", "equation", "table", "figure"]
    text: str | None = None          # paragraph/list/heading text (masked)
    items: list[str] | None = None   # list items
    passthrough: str | None = None   # LaTeX, table HTML or figure ref
    sentence_ids: list[str] = []

class Sentence(BaseModel):
    id: str
    text: str                        # masked

class Section(BaseModel):
    id: str
    order: int
    heading: str
    level: int
    blocks: list[Block]
    sentences: list[Sentence]
    key_terms: list[str]
    placeholders: dict[str, str]     # "[EQ1]" -> original

# ---- LLM output: sentences prompt ----
class FigurativePhrase(BaseModel):
    phrase: str                      # verbatim from source sentence
    literal: str

class SentenceAdaptation(BaseModel):
    id: str
    simplified: str                  # may contain several sentences
    figurative: list[FigurativePhrase] = []
    implicit: str | None = None

class SentencesOutput(BaseModel):
    sentences: list[SentenceAdaptation]

# ---- LLM output: aids prompt ----
class GlossaryEntry(BaseModel):
    term: str
    definition: str

class AidsOutput(BaseModel):
    preview: str
    key_points: list[str] = Field(min_length=3, max_length=7)
    glossary: list[GlossaryEntry]
    steps: list[str] | None = None

# ---- stored ----
class ValidationResult(BaseModel):
    passed: bool
    errors: list[str]
    attempts: int

class SectionAdaptation(BaseModel):
    section_id: str
    sentences: list[SentenceAdaptation]
    aids: AidsOutput
    model: str
    prompt_versions: dict[str, str]  # {"sentences": "v1", "aids": "v1"}
    schema_version: str
    validation: ValidationResult
    flagged_sentence_ids: list[str] = []

class Profile(BaseModel):
    presets: list[Literal["autism", "adhd", "dyslexia"]]
    features: dict[str, bool]        # flags from the table in 4.7
    display: dict[str, str | float]  # CSS variable values
```

## 6. Example section adaptation

Input sentence `s-3-4`: "Natural selection is the engine that drives evolution; over time, the fittest survive and pass on their traits."
Key terms: `natural selection`, `evolution`, `fittest`, `traits`.

```json
{
  "id": "s-3-4",
  "simplified": "Natural selection is the main cause of evolution. Over many generations, the fittest living things survive more often and pass on their traits to their offspring.",
  "figurative": [{"phrase": "the engine that drives", "literal": "the main cause of"}],
  "implicit": "\"Fittest\" means best suited to the environment, not strongest."
}
```

## 7. Validation (`adapt/validate.py`) — R8

Each check is a pure function `(input, output) -> list[str]` of error messages, so each is easy to unit test and to feed back to the LLM.

| ID | Check | Applies to | Requirement |
|---|---|---|---|
| V1 | Output parses into the schema | both prompts | R8.1 |
| V2 | Output IDs match input IDs exactly (none missing, extra or duplicated) | sentences | R8.2 |
| V3 | Every key term in the batch appears in the joined simplified text (case-insensitive, lemma match through spaCy) | sentences | R8.3 |
| V4 | Every number and placeholder of each source sentence appears in its simplified text | sentences | R8.4 |
| V5 | Flesch Reading Ease of the simplified text ≥ source score − tolerance (default 5); skipped below 100 words | sentences | R8.5 |
| V6 | `len(simplified) ≥ 0.3 × len(source)` per sentence | sentences | R8.6 |
| V7 | Each figurative phrase occurs verbatim in its source sentence; failing phrases are dropped (a warning, not a retry) | sentences | R4.3 |
| V8 | Glossary covers every key term in the section | aids | R5.2 |
| V9 | Output contains no Markdown or HTML (`<tag>`, `**`, `#` at line start, backticks) | both | R7.2 |

**Retry policy:** if any check other than V7 fails, retry up to 2 times with the error messages (R8.7). After the last attempt:

- sentences prompt: sentences that still fail V3, V4 or V6 fall back to their original text and are added to `flagged_sentence_ids`; if V1 or V2 still fail, the whole batch falls back to the original;
- aids prompt: missing glossary terms are left out and the section is flagged; if V1 still fails, aids are omitted for that section.

The pipeline never blocks on a bad section: the reader always gets the original text where the adaptation failed, with a visible note (R8.8, R11.3).

Later (requirements, open question 2): V10, an LLM-judge pass that lists the claims in the source and checks each one is present in the adaptation.

## 8. Cost estimate — R1.6, R14.2

Before adaptation: `estimated_tokens_in = Σ (section tokens × 2 prompts + prompt overhead)`; `estimated_tokens_out ≈ 1.6 × section tokens` (simplified text plus notes plus aids); multiplied by the configured per-token prices of the model, plus a 15% allowance for retries. After adaptation the actual cost is the sum over `llm_calls`.

## 9. Error handling

| Situation | Behaviour |
|---|---|
| Unsupported, oversized or scanned file | Reject the upload with a clear reason (R1.4, R1.5). |
| Provider timeout or rate limit | Backoff and retry inside the adapter (up to 5 tries); then the section is marked `failed` and the document continues. |
| Validation failure after retries | Fall back to original text for the failing parts; flag them (section 7). |
| Process crash mid-document | On restart, resume from the sections not yet `done` (NFR-3). |
| Missing API key | Fail at startup with a message naming the missing variable. |
| Docling cannot parse | Try Marker for PDF; otherwise reject with the parser's error summary. |

## 10. Testing and evaluation

**Unit tests:** placeholder mask and unmask round trip; sentence ID stability; key-term extraction on fixtures; every validator (V1–V9) with passing and failing cases; profile merging; cache-key computation.

**Pipeline tests:** with `FakeLLMClient`: happy path; a failure followed by a successful retry; failure after all retries leading to a flagged fallback; resume after a simulated crash; a cache hit making no LLM call.

**Render tests:** snapshot HTML for each preset on a fixture section; a check that rendering performs no LLM call (the fake client raises if called); axe-core accessibility check on the rendered page through Playwright (NFR-1).

**Evaluation harness (`eval/`, R15):** `eval_data/` holds at least 20 sections from at least 4 subjects (for example biology, physics, history, economics), each with expected key terms. `nueoro eval` runs the real pipeline and writes `eval_reports/{date}_{model}_{prompt_versions}.json` and a Markdown summary: validation pass rate, retry rate, key-term preservation, readability change, cost and flagged sections. `nueoro eval --export-review` writes a review sheet (CSV) with the original, the adaptation, and rubric columns (accuracy, completeness, literalness, clarity; scored 1–5) for subject experts and neurodivergent reviewers.

**Release gate for prompt or model changes:** validation pass rate ≥ 95%, key-term preservation 100% on passed sections, and human rubric accuracy averaging ≥ 4.5 on a sample of 10 sections.

## 11. Future extensions (not in the MVP)

- Fine-tune a small open model (LoRA, from Hugging Face) on reviewed adaptations, collected only from opted-in documents (R13.3), to cut cost and allow self-hosting.
- Publisher review portal: a reviewer edits flagged sentences; edits become training data.
- OCR for scanned PDFs.
- Claim-level fidelity checking (V10).
