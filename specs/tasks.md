# Tasks: Neurodivergent Textbook Adaptation (MVP)

References: [requirements.md](requirements.md), [design.md](design.md).

Each task lists the requirements it satisfies. Work top to bottom: each phase builds on the one before. Every task includes its tests; a task is done when its tests pass offline (NFR-4).

## Phase 0: Project setup

- [x] **0.1 Create the project skeleton**
  - `uv init`, Python 3.12, `src/nueoro/` layout from design §3.
  - Add dependencies: fastapi, uvicorn, pydantic, pydantic-settings, httpx, docling, spacy, textstat, jinja2; dev: pytest, pytest-asyncio, syrupy, ruff, playwright.
  - Download `en_core_web_sm` in a setup script.
  - `.env.example` with `LLM_PROVIDER`, `LLM_MODEL`, API key variables, price per token, concurrency.
  - _Requirements: NFR-5, R13.4_
- [x] **0.2 Add configuration** (`config.py`) with pydantic-settings; fail at startup naming any missing variable.
  - _Requirements: R13.4; design §9_
- [x] **0.3 Set up ruff and pytest** and a `make check` (or `uv run`) command that runs lint and tests.

## Phase 1: Data models

- [x] **1.1 Write all pydantic models** from design §5 in `models.py`, with `SCHEMA_VERSION`.
  - Test: `SentencesOutput.model_json_schema()` and `AidsOutput.model_json_schema()` produce valid JSON Schema; the design §6 example parses.
  - _Requirements: R7.1_

## Phase 2: Ingest and prepare (no LLM)

- [x] **2.1 Parse documents** (`ingest/parse.py`) with Docling into `Document → Section → Block`.
  - Sections split at the configured heading level; equations, tables and figures as passthrough blocks.
  - Size, format and scanned-PDF checks with clear error messages.
  - Tests: one fixture each for PDF, DOCX and EPUB; a scanned PDF; an oversized file.
  - _Requirements: R1.1–R1.5_
- [x] **2.2 Mask and unmask placeholders** (`ingest/placeholders.py`) for inline math, citations and figure or equation references.
  - Test: mask → unmask returns the original text exactly, for every fixture.
  - _Requirements: R2.2_
- [x] **2.3 Segment sentences with stable IDs** (`nlp/segment.py`).
  - Test: same input produces the same IDs; list items are segmented; abbreviations such as "e.g." do not split sentences.
  - _Requirements: R2.1_
- [x] **2.4 Extract key terms** (`nlp/terms.py`) as in design §4.2.
  - Tests: on 3 hand-labelled fixture sections, recall of expected terms ≥ 80%.
  - _Requirements: R2.3_
- [x] **2.5 Batch sections** by token budget on paragraph boundaries, giving each batch the key terms that occur in it.
  - _Requirements: R2.4_
- [x] **2.6 Add readability helpers** (`nlp/readability.py`) wrapping textstat.
  - _Requirements: R8.5_

## Phase 3: Storage

- [x] **3.1 Create the SQLite schema** (`store/db.py`) from design §4.6, in WAL mode, with migration on startup.
  - _Requirements: R9.2, R14.1, NFR-5_
- [x] **3.2 Implement document and section CRUD**, including delete that removes files, rows and unreferenced adaptations.
  - Test: after delete, no rows or files remain for the document.
  - _Requirements: R13.1, R13.2_
- [x] **3.3 Implement the adaptation cache**: cache key from design §4.5; get and put.
  - Test: same section text, prompt versions and model give a hit; any change gives a miss.
  - _Requirements: R9.2, R9.3_

## Phase 4: LLM client and prompts

- [x] **4.1 Define the `LLMClient` protocol and `LLMResult`** (`llm/client.py`) and a factory that picks the adapter from configuration.
  - _Requirements: R7.3_
- [x] **4.2 Build `FakeLLMClient`** returning recorded responses by request hash, with a mode that raises if called (for render tests).
  - _Requirements: NFR-4_
- [ ] **4.3 Choose the first provider and model** (requirements, open question 1): run 3 fixture sections through 2–3 candidates by hand; compare structured-output reliability, quality and cost. Record the decision in `design.md`.
- [x] **4.4 Implement the first provider adapter** using native structured output, with transport retries and backoff; log tokens and latency.
  - Test: a recorded HTTP exchange (no live calls in CI).
  - _Requirements: R7.1, R14.1; design §9_
- [x] **4.5 Write `sentences.v1.md` and `aids.v1.md`** following design §4.4, plus the retry addendum template.
  - _Requirements: R4.1, R4.2, R5.1, R5.3, R6.1–R6.4, R7.2, R7.4_

## Phase 5: Validation

- [x] **5.1 Implement validators V1–V9** (`adapt/validate.py`) as pure functions returning error messages.
  - Tests: a passing and a failing case for each validator.
  - _Requirements: R8.1–R8.6, R4.3, R5.2, R7.2_
- [x] **5.2 Implement the fallback rules** from design §7: per-sentence fallback, whole-batch fallback, aids omission, `flagged_sentence_ids`.
  - _Requirements: R8.8, R8.9_

## Phase 6: Adaptation pipeline

- [x] **6.1 Adapt one batch**: run the sentences and aids calls concurrently → validate → retry up to 2 times with the errors → fall back.
  - Tests with the fake client: happy path; fail-then-pass; fail all attempts.
  - _Requirements: R8.7, R8.8_
- [x] **6.2 Adapt one section**: cache check, batches, merge, unmask placeholders, store adaptation, validation and call logs.
  - Test: a cache hit makes no LLM call.
  - _Requirements: R9.1, R9.3, R14.1_
- [x] **6.3 Adapt a whole document** with a concurrency limit, document and section status, and resume after a crash.
  - Test: simulate a crash after 2 of 5 sections; on restart only 3 sections call the LLM.
  - _Requirements: R14.3, NFR-2, NFR-3_
- [x] **6.4 Estimate cost and record actual cost** (design §8).
  - _Requirements: R1.6, R14.2_

## Phase 7: Rendering (no LLM)

- [x] **7.1 Define profiles and presets** (`render/profiles.py`) with the defaults table from design §4.7 and merge rules for combined presets.
  - Tests: each preset; Autism + ADHD union; individual overrides.
  - _Requirements: R3.1–R3.3_
- [x] **7.2 Write the HTML templates**: section layout, preview at top, key points at end, glossary panel, steps as a numbered list, paired adapted and original sentences with `data-sid`, inline notes for figurative and implicit meaning, flagged-sentence markers, passthrough blocks.
  - Tests: snapshot per preset; render with the raising fake client to prove no LLM call.
  - _Requirements: R10.1, R10.7, R10.8, R11.3, R9.4_
- [x] **7.3 Write `reader.css`** driven by CSS custom properties; low-sensory theme; `prefers-reduced-motion`; contrast ≥ 4.5:1.
  - _Requirements: R10.2, R10.6, NFR-1_
- [x] **7.4 Write `reader.js` toggles and settings**: per-paragraph and global original/adapted toggles; settings panel; profile saved to `localStorage` and reapplied.
  - _Requirements: R3.4, R3.5, R11.1, R11.2_
- [x] **7.5 Add the chunked view, focus mode and reading ruler** to `reader.js`.
  - _Requirements: R10.3–R10.5_
- [x] **7.6 Add text-to-speech**: one utterance per sentence, highlight the current one, play, pause, skip and rate controls.
  - _Requirements: R12.1–R12.3_
- [x] **7.7 Check accessibility**: Playwright + axe-core on the rendered fixture for each preset; keyboard-only walkthrough of every control.
  - _Requirements: NFR-1_
- [x] **7.8 Check render performance**: a 2,000-word cached section renders in under 300 ms.
  - _Requirements: R10.9_

## Phase 8: API and CLI

- [x] **8.1 Build the FastAPI routes** from design §4.8, with background adaptation on an asyncio task and semaphore.
  - Tests: upload → adapt (fake client) → read → delete, end to end.
  - _Requirements: R1, R13.2, R14.3_
- [x] **8.2 Write a simple upload page**: file input, cost estimate, "Adapt" button, progress, link to the reader.
  - _Requirements: R1.6, R14.3_
- [x] **8.3 Build the CLI** (`nueoro ingest | adapt | render | eval`).

## Phase 9: Evaluation

- [ ] **9.1 Build the evaluation set**: at least 20 sections from at least 4 subjects, from openly licensed textbooks (for example OpenStax), with expected key terms.
  - _Requirements: R15.1_
- [x] **9.2 Build the `nueoro eval` command and report** (design §10).
  - _Requirements: R15.2, R15.3_
- [x] **9.3 Build the review export** with the rubric columns.
  - _Requirements: R15.4_
- [ ] **9.4 Run the first evaluation** with the chosen model; tune the prompts to v2 if below the release gate; record the results.
  - _Design §10 release gate_

## Phase 10: Pilot readiness

- [x] **10.1 Write privacy notes** in the UI: where files are stored, how to delete them, training opt-in off by default.
  - _Requirements: R13.3_
- [ ] **10.2 Get a copyright and licensing review** for pilot use (requirements, open question 3).
- [ ] **10.3 Run co-design sessions** with autistic, ADHD and dyslexic students: review the presets table and the rubric; update the defaults in `profiles.py`.
  - _Requirements: open question 4_
- [x] **10.4 Write a README**: setup, configuration, running the API and CLI, running the evaluation.

## Later (after the MVP)

- [ ] V10 claim-level fidelity check with an LLM judge (open question 2).
- [ ] Publisher review portal for flagged sentences.
- [ ] Fine-tune a small open model on reviewed, opted-in adaptations.
- [ ] OCR for scanned PDFs.
