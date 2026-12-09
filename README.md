# NeuriRead

Adapts academic textbook chapters for autistic, ADHD and dyslexic students **without lowering the academic level**. Every concept and key term survives; adaptation adds explanation and structure.

- The LLM does language work only (simplify sentences, explain figurative language and implied meaning, write a preview, key points, glossary and steps) and returns JSON.
- Python does everything else: parsing, sentence IDs, key terms, fidelity checks with retries and fallback to the original, caching, and rendering for each reader profile with no further LLM calls.

Plan: [PLAN.md](PLAN.md). Specs: [requirements](specs/requirements.md), [design](specs/design.md), [tasks](specs/tasks.md).

## Run it locally (quick start)

```bash
uv sync                      # install dependencies (needs https://docs.astral.sh/uv/)
cp .env.example .env         # then set LLM_PROVIDER, LLM_MODEL and LLM_API_KEY in .env
uv run nueoro serve          # open http://127.0.0.1:8000 and upload a chapter
```

No API key yet? `LLM_PROVIDER=fake uv run nueoro serve` runs offline and returns the text unchanged.

## Plan

**The LLM writes content as data. Python decides how it is shown.** We start with LLM API calls as a proof of concept and later fine-tune a small open model for the task.

```
upload -> Python: parse, split into sections and sentences, extract key terms
       -> LLM: language tasks only, returns JSON
       -> Python: check the output (retry or fall back to the original)
       -> store once per section
       -> Python: render for each reader's profile (no further LLM calls)
```

Presets (Autism, ADHD, Dyslexia) are starting points: readers combine them and switch any feature on or off. Autism comes first, because its needs are mostly language-level, where an LLM adds something existing reading tools do not.

| Stage | Goal | Status |
|---|---|---|
| 1. Proof of concept | Adapt one chapter faithfully: two JSON calls per section, Python checks, fallback, HTML per preset | Built; 20-section evaluation set still to do |
| 2. MVP reader | Real students can use it: upload, progress, cache, reader features, privacy; pilot with students | Built; pilot and co-design still to do |
| 3. Training dataset | 3,000 to 10,000 validated, reviewed examples from a large teacher model | Not started |
| 4. Fine-tune a small model | 3B to 8B open model with QLoRA, served with vLLM; hybrid routing with the large model | Not started (plugs in via `openai_compat`) |
| 5. Scale | Review portal, claim-level checks, OCR, more subjects and languages, licensing review | Not started |

Details and "done when" criteria for each stage: [PLAN.md](PLAN.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv.

```bash
uv sync                                   # dependencies (CPU-only PyTorch for Docling)
cp .env.example .env                      # then pick a provider and set LLM_API_KEY
uv run playwright install chromium        # only for the browser tests
```

The first PDF you parse downloads Docling's layout models (a few hundred MB, about a minute).

## Configuration

All settings are environment variables (or `.env`); see [.env.example](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `fake` | `anthropic`, `openai_compat` (any OpenAI-compatible API, hosted or self-hosted), or `fake` for offline runs (returns the source text unchanged) |
| `LLM_MODEL` | | the provider's model id, e.g. `claude-opus-5-5` or the name a vLLM server serves |
| `LLM_API_KEY` | | key for the selected provider (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` also work); not needed for a server on localhost; never logged |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | `openai_compat` only: the API's base URL |
| `LLM_JSON_MODE` | `json_schema` | `openai_compat` only: `json_schema` (strict structured outputs), `json_object` (JSON mode), or `prompt` (schema in the prompt only) |
| `LLM_EFFORT` | | reasoning effort `low`/`medium`/`high`, sent only when set |
| `PRICE_IN_PER_MTOK`, `PRICE_OUT_PER_MTOK` | 0 | USD per million tokens, for cost estimates |
| `CONCURRENCY` | 4 | sections adapted at once |
| `TOKEN_BUDGET` | 3000 | input tokens per sentences call before a section is split |
| `HEADING_LEVEL` | 2 | sections start at headings of this level or above |
| `DATA_DIR` | `data` | uploads and the SQLite database |

## Switching models

The pipeline is model-agnostic: prompts, validation, caching and rendering are the same for every model, and the cache key includes the model, so switching never mixes results. To switch, change `.env` only; `.env.example` has ready-made blocks for Anthropic, OpenAI, Gemini, DeepSeek, OpenRouter, vLLM and Ollama. Models without strict structured outputs work too (`LLM_JSON_MODE=json_object` or `prompt`): Python validates every answer and retries, so a weaker model shows up as more retries and flagged sentences, which `nueoro eval` measures.

To add a provider with its own API, write one adapter with `complete_json(system, user, schema) -> LLMResult` in `src/nueoro/llm/providers/` and add it to `make_client` in `llm/client.py`.

## Run

```bash
uv run nueoro serve                          # web app on http://127.0.0.1:8000
uv run nueoro ingest chapter.pdf             # parse; prints the id and cost estimate
uv run nueoro adapt <id>                     # call the LLM (or --provider fake)
uv run nueoro render <id> --preset autism,adhd -o out.html
uv run nueoro list
uv run nueoro delete <id>
```

API: `POST /documents` (upload), `GET /documents/{id}` (status, progress, cost), `POST /documents/{id}/adapt`, `GET /documents/{id}/read?preset=autism&preset=adhd`, `GET /documents/{id}/sections/{sid}`, `DELETE /documents/{id}`.

## Evaluate

```bash
uv run nueoro eval --provider fake           # offline, checks the harness
uv run nueoro eval --export-review           # real model: costs money
```

Reports go to `eval_reports/{date}_{model}_{prompts}.json|.md`; `--export-review` adds a CSV with rubric columns for reviewers. See [eval_data/README.md](eval_data/README.md).

## Tests

```bash
make check            # ruff + fast tests (offline, fake LLM)
make test-all         # adds PDF parsing and browser accessibility tests
```

## Layout

```
src/nueoro/
  ingest/     parse.py (Docling → sections), placeholders.py, prepare.py (segment, terms, batches)
  nlp/        segment.py, terms.py, readability.py
  llm/        client.py (protocol, factory), prompting.py, prompts/*.vN.md, providers/
  adapt/      pipeline.py (retries, fallback, cache, resume, cost), validate.py (V1–V9)
  store/      db.py (SQLite, WAL)
  render/     profiles.py, html.py, templates/, static/ (reader.css, reader.js, fonts)
  api/app.py  cli.py  service.py  eval/run.py
```

Atkinson Hyperlegible is bundled under the SIL Open Font License (`src/nueoro/render/static/fonts/OFL.txt`).
