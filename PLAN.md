# NeuriRead: Plan by Stage

## Core idea

**The LLM writes content as data. Python decides how it is shown.**

```
upload -> Python: parse, split into sections and sentences, extract key terms
       -> LLM: language tasks only, returns JSON
       -> Python: check the output (retry or fall back to the original)
       -> store once per section
       -> Python: render for each reader's profile (no further LLM calls)
```

| Work | Done by |
|---|---|
| Explain idioms and metaphors; make implicit meaning explicit | LLM |
| Section preview, key points, glossary, step-by-step versions | LLM |
| Simplify sentences while keeping every key term, number and claim | LLM |
| Parse PDF / DOCX / EPUB; keep equations, tables and figures untouched | Python |
| Sentence IDs, key-term extraction, readability scores | Python |
| Fidelity checks (terms kept, numbers kept, nothing dropped, not harder to read) | Python |
| Fonts, spacing, line length, colours, chunking, focus mode, reading ruler, text-to-speech | Python + browser |

Presets (Autism, ADHD, Dyslexia) are only starting points. Readers can combine them and switch any feature on or off. Autism is the first focus, because its needs are mostly language-level, which is where an LLM adds something existing reading tools do not.

---

## Stage 1: Proof of concept (scripts + LLM API)

**Goal:** show that one textbook chapter can be adapted faithfully.

- Python scripts: parse one chapter, split it into sentences with IDs, extract key terms, mask equations and citations as placeholders.
- Two LLM API calls per section, both returning JSON against a fixed schema:
  - **sentence call:** simplified version, figurative phrases with literal meanings, implicit meaning;
  - **section call:** preview, key points, glossary, steps.
- Python checks every output; a failure is retried up to twice with the errors fed back, then falls back to the original text with a visible note.
- Render a static HTML page per preset, with an original/adapted toggle.
- Small evaluation set: about 20 sections from 4 subjects, using openly licensed textbooks (for example OpenStax).

**Done when:** at least 95% of sections pass the checks, no key terms are lost, and subject experts rate accuracy highly on a sample.

## Stage 2: MVP reader

**Goal:** real students can use it.

- Upload page, background adaptation with progress, cost estimate before starting.
- Cache: each section is adapted once and shared by every profile.
- Reader: presets, display settings, chunked view, focus mode, reading ruler, text-to-speech with highlighting.
- Privacy: local storage, delete on request, no training on uploads without opt-in.
- Pilot with autistic, ADHD and dyslexic students; co-design the preset defaults with them.

**Done when:** pilot students show equal or better comprehension on adapted text, measured against the original.

## Stage 3: Build the training dataset

**Goal:** turn validated output into training data for our own model.

- Run a large **teacher** model over many openly licensed textbooks with the Stage 1 prompts.
- Keep only outputs that pass every check; have experts and neurodivergent reviewers score a sample.
- Add reviewer corrections and opted-in user data.
- Check licences: prefer an open-weights teacher, since some commercial API terms forbid training on their outputs.

**Done when:** 3,000 to 10,000 clean, reviewed examples.

## Stage 4: Fine-tune a small model

**Goal:** lower cost, self-hosting for privacy, a stable model we control.

- Fine-tune a small open model (3B to 8B, from Hugging Face) with QLoRA on the Stage 3 data.
- Serve it with vLLM using JSON-constrained output; it plugs into the same client interface as the API.
- **Hybrid routing:**
  - small model handles the sentence call (most of the tokens);
  - large model keeps the section call (glossary and definitions need broad subject knowledge);
  - if the small model fails the checks twice, that batch goes to the large model.

**Done when:** the small model scores close to the large model on the evaluation set.

## Stage 5: Scale

- Review portal where publishers or teachers fix flagged sentences; fixes feed back into training.
- Claim-level fidelity check (a second model verifies every source claim survived).
- OCR for scanned PDFs, more subjects, more languages.
- Copyright and licensing review before offering beyond a pilot.
