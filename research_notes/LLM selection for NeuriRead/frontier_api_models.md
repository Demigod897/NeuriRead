# Frontier closed-weights LLM APIs: candidates for the NeuriRead proof of concept (as of 6 Dec 2026)

Scope note: the facts below come from official provider pages fetched on 2026-12-06 unless marked "(secondary)". The model landscape has moved past the names in the brief. OpenAI's current family is **GPT-6.x (Astra / Sol / Terra / Luna)**, Google's is **Gemini 4 (Carbon / Neon / Hydrogen)** plus Gemini 3.8 Flash and 3.5 Flash-Lite, and Anthropic's is **Claude Fable 5.2 / Opus 5.5 / Sonnet 5.5 / Haiku 5.5**. Some fetches returned summarized text rather than the raw page, and some quotes are fragments because of fetch-tool limits. Contract language should be re-read in full before relying on it legally.

---

## 1. Which models are current from each provider (exact names/IDs, and what is deprecated)?

### Takeaway
The current frontier closed APIs are Anthropic Claude Fable 5.2 / Opus 5.5 / Sonnet 5.5 / Haiku 5.5, OpenAI GPT-6.2 Astra / GPT-6.2 Sol / GPT-6.1 Terra / GPT-6 Luna, Google Gemini 4 Carbon / Neon / Hydrogen with Gemini 3.8 Flash and 3.5 Flash-Lite, xAI Grok 4.7, and Meta's new closed Muse API (Muse Wonder / Spark / Ember). Mistral's flagship (Large 4), Amazon's newest model (Ergo), and AI21's Jamba line are now **open-weight**. Cohere's newest is Command A+ (05-2026). Amazon Nova 2 Pro is still in preview. Reka has no current frontier model.

### Cited Findings

**Anthropic (Claude)**
- The current lineup, with API IDs equal to aliases (every ID is a pinned snapshot): **Claude Fable 5.2 `claude-fable-5-2`**, **Claude Opus 5.5 `claude-opus-5-5`**, **Claude Sonnet 5.5 `claude-sonnet-5-5`**, and **Claude Haiku 5.5 `claude-haiku-5-5`**. All four have a 1M-token context, 128K max output, Jun 2026 knowledge cutoff, and adaptive thinking. Thinking is "always on" for Fable 5.2 and Opus 5.5. Default effort is high for Fable and Sonnet, medium for Opus and Haiku. Anthropic says "start with Claude Opus 5.5 for most workloads" — [Anthropic models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Retirement is not sooner than: Fable 5.2 Nov 9 2027, Opus 5.5 Sep 22 2027, Sonnet 5.5 Sep 28 2027, Haiku 5.5 Oct 7 2027 — [Anthropic models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Still available but older: Fable 5.1, Fable 5, Opus 5, Opus 4.8/4.7/4.6/4.5, Sonnet 5, Sonnet 4.6, and Haiku 4.5. Opus 4.5 is "deprecated on the Claude API". Opus 4.1, Opus 4, Sonnet 4.5, and Sonnet 4 are **retired** on the Claude API and remain only on some cloud platforms. Claude Mythos 5.x is "limited availability" (verified orgs only, e.g. the Cyber Verification Program) — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing); [Anthropic rate limits](https://platform.claude.com/docs/en/api/rate-limits)
- The same models are on Amazon Bedrock (e.g. `anthropic.claude-opus-5-5`, `global.anthropic.claude-fable-5-2`), Google Cloud, Microsoft Foundry, and Claude Platform on AWS — [Anthropic models overview](https://platform.claude.com/docs/en/about-claude/models/overview)

**OpenAI**
- **GPT-6.2 Astra (`gpt-6.2-astra`)** and **GPT-6.2 Sol (`gpt-6.2-sol`)** were released Nov 17 2026. Astra is the frontier model and Sol the cheaper everyday model. Both ship with an "Ultrafast" API option — [OpenAI launch post](https://openai.com/index/introducing-gpt-6-2-astra-sol); [9to5Google (secondary)](https://9to5google.com/2026/11/17/openai-releases-gpt-6-2-astra-and-sol/)
- Other current GPT-6 models on the pricing page: `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6-sol`, and `gpt-6-luna` (Luna is the nano-class tier at $0.10/$0.50). The GPT-5.6 tiers are `gpt-5.6-sol`, `gpt-5.6-terra`, and `gpt-5.6-luna`. Older models still listed and priced: gpt-5.5 / 5.5-pro, gpt-5.4 / 5.4-pro / 5.4-mini / 5.4-nano, gpt-5.2 / 5.2-pro, gpt-5.1, gpt-5 / 5-mini / 5-nano / 5-pro, gpt-4.1 / 4.1-mini, gpt-4o / 4o-mini, o3, and o3-pro. The pricing page marks none of them as deprecated — [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
- The o-series has effectively been folded in. Only `o3` and `o3-pro` remain on the pricing page — [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
- OpenAI reportedly scrapped a planned GPT-6.1 Astra in October 2026 after it failed internal safety/alignment testing — [Gagadget (secondary)](https://gagadget.com/en/734695-openai-ships-gpt-62-astra-seven-weeks-after-scrapping-61/)
- Fine-tuning is "closed to new users". The fine-tunable models listed are gpt-4.1, gpt-4.1-mini, gpt-4o, and gpt-4o-mini. Flex processing is being "wound down". "Priority processing was renamed Fast mode on July 30, 2026" — [OpenAI pricing](https://developers.openai.com/api/docs/pricing)

**Google (Gemini)**
- Current text models on the Gemini API pricing page:
  - **Gemini 4 Carbon `gemini-4-carbon`**, **Gemini 4 Neon `gemini-4-neon`**, and **Gemini 4 Hydrogen `gemini-4-hydrogen`**.
  - **Gemini 3.8 Flash `gemini-3.8-flash`**. Gemini 3.6 Flash is labeled "previous generation".
  - **Gemini 3.5 Flash-Lite `gemini-3.5-flash-lite`** and Gemini 3.1 Flash-Lite `gemini-3.1-flash-lite`.
  - Gemini 3.1 Pro is still **Preview** (`gemini-3.1-pro-preview`), and Gemini 3 Flash is Preview (`gemini-3-flash-preview`).
  - Gemini 2.5 Flash-Lite is still listed.
  - [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- **Gemini 4 Argon `gemini-4-argon` is deprecated.** "Effective December 15, 2026" API requests route to Gemini 4 Carbon at Carbon rates — [Gemini API pricing](https://aistudio.google.com/docs/pricing). Argon launched to developers around Oct 13 2026 — [The New Stack via search (secondary)](https://thenewstack.io/gemini-4-argon-live/)
- Gemini 4 Neon was released Nov 18 2026 — [BenchLM (secondary)](https://benchlm.ai/frontier-ai-models)
- Gemini 4 models list a 1M context — [Artificial Analysis leaderboard](https://artificialanalysis.ai/leaderboards/models). Argon's official doc lists a shared 1,048,576-token input+output window — [Gemini API "latest model" doc via search](https://ai.google.dev/gemini-api/docs/latest-model)

**xAI (Grok)**
- Current text models: **`grok-4.7`** (500k context), `grok-4.6`, `grok-4.5`, **`grok-4.3`** (1M context), `grok-4.20-0309-reasoning`, `grok-4.20-0309-non-reasoning`, and `grok-4.20-multi-agent-0309` — [xAI models (docs.grok.com)](https://docs.grok.com/docs/models)
- xAI docs now redirect to docs.grok.com. Artificial Analysis lists the company as "SpaceXAI", and the enterprise terms reportedly moved from X.AI LLC to "SpaceX Super Intelligence LLC" — [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models); [xAI enterprise terms via search (secondary)](https://x.ai/legal/enterprise/terms-of-service)

**Mistral**
- **Mistral Large 4** (v26.10, ~1T-param MoE, "Le Chonk") had its **weights released Oct 29 2026** under the "Mistral Ecosystem Open-Weight License" (modified MIT). Hosting it as a model-as-a-service needs a separate commercial licence. So Mistral's flagship is no longer closed — [Mistral news (via search)](https://mistral.ai/news/mistral-large-4-oss/); [Digital Applied (secondary)](https://www.digitalapplied.com/blog/mistral-large-4-open-weights-price-comparison)
- Other current models: Mistral Small 4 (v26.03), Ministral 3 (14B/8B/3B), and Magistral Small/Medium. **Mistral Medium 3.5** (`mistral-medium-3-5`, the last clearly closed mid-tier) was **deprecated Oct 31 2026, retiring Apr 30 2027**. Mistral Large 3 (`mistral-large-2512`) has the same dates — [Mistral models overview](https://docs.mistral.ai/getting-started/models/models_overview/)

**Cohere**
- Live Command models:
  - `command-a-plus-05-2026`: 128k context, 64k max output, text and image.
  - `command-a-03-2025`: 256k context, 8k output.
  - `command-a-reasoning-08-2025`: 256k context, 32k output.
  - Also `command-a-vision-07-2025`, `command-a-translate-08-2025`, `command-r7b-12-2024`, `command-r-08-2024`, and `command-r-plus-08-2024`.
  - `command`, `command-light`, `command-r`, and `command-r-plus` (aliases) were deprecated Sept 15 2025.
  - [Cohere models](https://docs.cohere.com/docs/models)

**Amazon**
- Nova 2 Lite and **Nova 2 Pro (Preview)** launched at re:Invent 2025 — [AWS What's New](https://aws.amazon.com/about-aws/whats-new/2025/12/nova-2-foundation-models-amazon-bedrock). I found no Nova 2 Pro GA or "Nova 3" announcement — [search, Dec 2026](https://cloudprice.net/models/amazon-nova-2-pro-preview)
- **Amazon Ergo**, Amazon's first open-weight frontier model, was released Dec 1 2026 — [LLM Gateway timeline (secondary)](https://llmgateway.io/timeline). Artificial Analysis also lists it as open weights — [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models)

**AI21, Reka**
- AI21: Jamba Mini 2 (2026-01 snapshot, Apache 2.0), Jamba 3B, and Jamba Large 1.7, all open-weight — [nhimg.org (secondary)](https://nhimg.org/ai21-jamba-llm-models-guide). AI21's own docs list Jamba Mini 1.7 as deprecated 2026-02-01 — [AI21 docs](https://docs.ai21.com/docs/jamba-foundation-models)
- Reka: Reka Core (closed, April 2024) and Reka Flash 3 (open, 2025), plus Reka Edge `reka-edge-2603` (~7B VLM, Mar 2026). There is no 2026 frontier text model — [nhimg.org (secondary)](https://nhimg.org/reka-llm-models-guide)

**Other notable closed APIs (late 2026)**
- **Meta Model API (closed Muse models)**:
  - `muse-wonder-1.0`.
  - `muse-spark-1.3` and `muse-spark-1.2`, each with a cheaper `-contributor` variant labelled "Used to improve our products".
  - `muse-spark-1.1`.
  - `muse-ember-1.0`.
  - All have a 1M context. `muse-wonder-full-1.0` is subscription-only in Muse Code.
  - [Meta Model API](https://dev.meta.ai/products/meta-model-api/)
- MiniMax M4 (Dec 3 2026) is listed as proprietary — [LLM Gateway timeline (secondary)](https://llmgateway.io/timeline). Thinking Machines "Inkling 2 Small" appears on the Artificial Analysis index — [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models)

### Inferences
- For a December 2026 PoC, the realistic shortlist is **Claude (Opus 5.5 / Sonnet 5.5 / Haiku 5.5)**, **OpenAI (GPT-6.2 Sol / GPT-6.1 Terra / GPT-6 Luna, with Astra as a quality ceiling)**, and **Google (Gemini 4 Neon/Hydrogen, Gemini 3.8 Flash)**. xAI Grok 4.7 and Meta Muse are secondary options. Mistral, AI21, and Amazon (Ergo) belong in the open-weight track, which matters for distillation (see Q5).
- The brief's model names (Gemini 3.x Pro, GPT-5.x mini/nano, o-series) are one to two generations old. Using them in the PoC would mean benchmarking on superseded models.
- Gemini 3.1 Pro is still a preview more than a year on. Preview models are a poor base for a production pipeline.

### Gaps
- No official launch posts were fetched for Gemini 4 Carbon, Neon, or Hydrogen, so their release dates (other than Neon), max output, and knowledge cutoffs are unverified.
- Context window and max output for GPT-6.x come only from Artificial Analysis (1M), not from OpenAI's model pages.
- Whether Cohere Command A+ has open weights (earlier Command A weights were CC-BY-NC) was not verified.
- Amazon Nova's current lineup and prices could not be read: the Bedrock pricing tables did not render.

---

## 2. Per-token pricing, batch and caching discounts, and the cost to process one textbook

### Takeaway
List prices span about 80x, from roughly $0.10/$0.50 per M tokens (Claude Haiku 5.5, GPT-6 Luna) to $8/$40 (Claude Fable 5.2, GPT-6.2 Astra). Every major provider offers about 50% off for batch and 90–97.5% off for cached input. Under the heavy multi-call scenario below, one ~150k-word textbook costs:
- **about $1–2** on Haiku 5.5 or GPT-6 Luna;
- **about $11–40** on mid-tier models (Gemini 3.8 Flash, GPT-6.2 Sol, Grok 4.7, Sonnet 5.5);
- **about $75–145** on top-tier models;
- about half of each figure with batch.

These figures exclude reasoning ("thinking") tokens, which can be large.

### Cited Findings

**Anthropic (USD per M tokens: input / 5-min cache write / 1-h cache write / cache read / output; batch input / output)**
- Fable 5.2: $8 / $10 / $16 / $0.20 / $40. Batch $4 / $20.
- Opus 5.5: $4 / $5 / $8 / $0.20 / $20. Batch $2 / $10.
- Sonnet 5.5: $2 / $2.50 / $4 / $0.10 / $10. Batch $1 / $5.
- Haiku 5.5, prompts ≤100k tokens: $0.10 / $0.125 / $0.20 / $0.01 / $0.50. Batch $0.05 / $0.25. Prompts over 100k cost $0.50 in / $2.50 out.
- Older models: Sonnet 5 $2/$10, Opus 5 $5/$25, Haiku 4.5 $1/$5.
- [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Cache reads cost 0.025x base input on Fable 5.2 and 0.05x on Opus 5.5 and Sonnet 5.5 (0.1x on other models). "Batch API and prompt caching discounts can be combined" — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- "Claude 4.7 and later models … use a newer tokenizer … approximately 30% more tokens for the same text." In the same docs, "1M tokens is roughly 555k words" on the new tokenizer, versus about 750k words before — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing); [Anthropic models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Data-residency "us" inference costs a 1.1x multiplier. Fast mode costs 2x (e.g. Opus 5.5 $8/$40) and is not available with Batch. There is no free tier, and the minimum credit purchase is $5 — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)

**OpenAI (Standard: input / cached input / output; Batch)**
- gpt-6.2-astra: $8.00 / $0.40 / $40.00. Batch $4 / $0.20 / $20.
- gpt-6.2-sol: $2.00 / $0.10 / $10.00. Batch $1 / $0.05 / $5.
- gpt-6.1-terra: $1.00 / $0.05 / $5.00. Batch $0.50 / $0.025 / $2.50.
- gpt-6-luna: $0.10 / $0.01 / $0.50. Batch $0.05 / $0.005 / $0.25.
- gpt-6-astra: $10 / $1 / $50.
- gpt-5.4-mini: $0.75 / $0.075 / $4.50. gpt-5.4-nano: $0.20 / $0.02 / $1.25.
- Long-context (>272K input) rates are roughly 2x input and 1.5x output.
- [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
- "Regional processing (data residency) endpoints carry a 10% uplift" for models released on or after Mar 5 2026. Private Inference costs +40%. Background requests for GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra, and GPT-6 Luna are 30% cheaper (2-hour window) or 40% cheaper (8-hour window) — [OpenAI pricing](https://developers.openai.com/api/docs/pricing)

**Google Gemini API (paid Standard: input / output / context-cache; Batch = 50%)**
- Gemini 4 Carbon: $4.00 / $20.00 / $0.20.
- Gemini 4 Neon: $3.00 / $15.00 / $0.15.
- Gemini 4 Hydrogen: $1.50 / $7.50 / $0.075.
- **Gemini 3.8 Flash: $0.75 / $3.75 / $0.075 through 2026, rising to $1.50 / $7.50 / $0.15 from Jan 1 2027.**
- Gemini 3.5 Flash-Lite: $0.30 / $2.50 / $0.03.
- Gemini 3.1 Pro Preview: $2 / $12 (≤200k).
- Context-cache storage costs $0.50–$4.50 per M tokens per hour depending on model. Priority tier is about 1.8x Standard.
- [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- The Gemini Batch API costs "50% of the standard cost" — [Gemini Batch API](https://aistudio.google.com/docs/batch-api)

**xAI**
- Under 200k prompt tokens (input / cached / output): grok-4.7 $2.00 / $0.50 / $6.00, and grok-4.3 $1.25 / $0.20 / $2.50. At 200k or more, the price doubles "for all tokens in the request". Batch pricing is not given; "Not every model accepts Batch API requests" — [xAI models](https://docs.grok.com/docs/models)

**Others**
- Mistral pricing page: Mistral Large (4) "$0.5 in / $1.5 out", batch -50%, cache "up to 90%" off input — [Mistral pricing](https://mistral.ai/pricing). This conflicts with $0.70 / $0.07 cached / $2.10 reported at the weights release — [Digital Applied (secondary)](https://www.digitalapplied.com/blog/mistral-large-4-open-weights-price-comparison)
- Meta Muse (input / cached / output):
  - muse-wonder-1.0: $4.00 / $0.20 / $20.00.
  - muse-spark-1.3: $1.25 / $0.15 / $4.25.
  - muse-spark-1.3-contributor: $0.10 / $0.002 / $0.20 (data used to improve Meta's products).
  - muse-ember-1.0: $0.10 / $0.004 / $0.50.
  - [Meta Model API](https://dev.meta.ai/products/meta-model-api/)
- Cohere: the official per-token rates could not be retrieved. Aggregators report Command A at $2.50/$10 (archived May 2026 page) and Command A+ at $0.30/$1.50 (unverified). One analysis says Cohere's pricing page now shows few per-token rates — [Dupple (secondary)](https://dupple.com/learn/cohere-pricing); [PricePerToken (secondary)](https://pricepertoken.com/pricing-page/model/cohere-command-a-plus)
- Amazon Nova 2 Pro (Preview) is reported at $1.25 / $10.00, with cached input $0.31 — [Artificial Analysis](https://artificialanalysis.ai/models/nova-2-0-pro-preview). Another source reports $2.19 / $17.50 — [Getmaxim (secondary)](https://www.getmaxim.ai/bifrost/llm-cost-calculator/provider/bedrock/model/amazon.nova-2-pro-preview-20251202-v1-0). Bedrock Priority tier "is at 75% premium to Standard" and Flex is 50% off — [Bedrock pricing (via search)](https://aws.amazon.com/bedrock/pricing/)

**Per-textbook cost estimate (my own calculation from the list prices above)**

Assumptions:
- 150k words ≈ 200k tokens at about 1.33 tokens/word. For Claude 4.7+ models, all token counts are multiplied by 1.3 for the tokenizer.
- About 7,500 sentence-level calls (simplification, idioms, implicit meaning) at about 400 fresh input tokens and 150 output tokens each.
- About 100 sections × 5 study-aid calls = 500 section calls, at about 2,100 fresh input tokens and 800 output tokens each.
- A 2,000-token cached system prompt and schema on every call.
- A +15% overhead for fidelity retries.
- Resulting volume: about **4.7M fresh input, 18.4M cached-read input, and 1.75M output tokens per textbook** (about 6.1M / 23.9M / 2.3M on the Claude tokenizer).
- **Reasoning tokens, cache-write fees, and Gemini cache-storage fees are excluded.**

Per-textbook cost, synchronous price (batch at 50% off in brackets):

| Model | Sync | (Batch) |
|---|---|---|
| Claude Fable 5.2 | $144 | ($72) |
| GPT-6.2 Astra | $115 | ($57) |
| Claude Opus 5.5 | $75 | ($37) |
| Gemini 4 Carbon | $57 | ($29) |
| Meta Muse Wonder | $57 | ($29) |
| Gemini 4 Neon | $43 | ($22) |
| Claude Sonnet 5.5 | $37 | ($19) |
| Grok 4.7 | $29 | (batch n/a) |
| GPT-6.2 Sol | $29 | ($14) |
| Gemini 3.8 Flash (2027 price) | $23 | ($11) |
| Gemini 4 Hydrogen | $22 | ($11) |
| Muse Spark 1.3 | $16 | ($8) |
| GPT-6.1 Terra | $14 | ($7) |
| Gemini 3.8 Flash (2026 price) | $11 | ($6) |
| Gemini 3.5 Flash-Lite | $6 | ($3) |
| Mistral Large 4 API | $6 | ($3) |
| Claude Haiku 5.5 | $2.0 | ($1.0) |
| GPT-6 Luna | $1.5 | ($0.8) |

Sources: prices from the pages cited above; arithmetic is my own.

### Inferences
- Because outputs are cached once per textbook section, LLM cost is a one-off per book. Even top-tier models cost tens of dollars per textbook, so the PoC decision should be driven by fidelity and ToS rather than price. At scale (thousands of books), mid- and low-tier models plus batch matter.
- Output tokens dominate cost (about 60–65% here). Keeping JSON outputs terse, for example omitting the unchanged original text from responses, is the biggest cost lever after model choice.
- Thinking is "always on" for Fable 5.2 and Opus 5.5. Per the models API notes, Sonnet 5.5 cannot fully disable thinking. GPT-6.x defaults to reasoning effort settings. For a language-rewrite task, setting the lowest effort could cut real costs substantially versus default effort. The table may understate costs at default effort by an unknown factor; measure this in the PoC.
- Gemini 3.8 Flash's price doubles on Jan 1 2027, so any PoC cost estimate made with it should use the 2027 rates.

### Gaps
- Real thinking-token overhead per model at low or medium effort for this task is unmeasured. I found no public figure.
- No official Cohere or Amazon Nova per-token prices were retrieved, and the Mistral Large 4 price conflicts ($0.5/$1.5 vs $0.70/$2.10).
- Anthropic's minimum cacheable prompt length per model was not checked. If the system prompt is below it, caching will not apply.

---

## 3. Structured outputs / JSON-schema enforcement, tool calling, and context windows

### Takeaway
Anthropic, OpenAI, Google, and xAI all now offer **constrained-decoding JSON-schema outputs that guarantee schema-valid JSON**, except for refusals, max-token truncation, and unsupported schema keywords. Each supports a different subset of JSON Schema, so NeuriRead's schemas should stick to the common core: objects, required fields, `additionalProperties: false`, enums, arrays, and `anyOf`. Python-side validation should be kept for length and other constraints. All current frontier models have 0.5–1M context, which is far more than per-section calls need.

### Cited Findings
- **Anthropic**: structured outputs are **stable (GA)**.
  - Set via `output_config.format` with `type: "json_schema"`, or `strict: true` on tools.
  - "Structured outputs guarantee schema-compliant responses through constrained decoding", described as "Always valid: No JSON parsing errors" and "No retries needed for schema violations".
  - Supported on all current models, including Fable 5.2, Opus 5.5, Sonnet 5.5, and Haiku 5.5, and on Bedrock, Google Cloud, and Foundry.
  - Unsupported: recursive schemas, `oneOf` (use `anyOf`), and `not`. Array `minItems` supports only 0 or 1.
  - Grammars are cached for 24h. "Changing the `output_config.format` parameter invalidates any prompt cache."
  - [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- **OpenAI**: Structured Outputs "constrains completed, non-refusal model output to your supplied JSON Schema". It recommends `gpt-6.2-astra` for new projects.
  - Apps must still handle refusals ("a refusal does not necessarily follow the schema") and incomplete responses (`max_output_tokens`).
  - The first request with a new schema has extra latency.
  - [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- **Google Gemini**: "the API compiles your JSON Schema into a state machine that constrains token generation" (Interactions API `response_format` with `mime_type: "application/json"` and `schema`).
  - Enforced: types, `required`, `additionalProperties`, `enum`, min/max for numbers, and `minItems`/`maxItems`.
  - `minLength`/`maxLength`, `uniqueItems`, and similar keywords are "silently" stripped: "the API automatically strips and ignores them".
  - Overly complex schemas return `400 INVALID_ARGUMENT`.
  - [Gemini structured output](https://aistudio.google.com/docs/structured-output)
  - Batch requests can carry a response schema and use context caching — [Gemini Batch API](https://aistudio.google.com/docs/batch-api)
- **xAI**: "When using supported schema features, the response is guaranteed to match your schema."
  - This is the broadest enforced subset: it includes `minLength`/`maxLength`, `pattern`, `oneOf`, recursive `$defs`, and min/max properties.
  - `not`, `if/then/else`, and `uniqueItems` are accepted but not enforced.
  - Tool arguments are always strict.
  - [xAI structured outputs](https://docs.grok.com/docs/guides/structured-outputs)
- Context windows:
  - Claude current models: 1M input, 128K output (up to 300K output on Batch with a beta header) — [Anthropic models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
  - GPT-6.2 Astra/Sol, Gemini 4 family, and Muse: 1M. Grok 4.7: 500k — [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models); [xAI models](https://docs.grok.com/docs/models)
  - Cohere Command A+: 128k, 64k output — [Cohere models](https://docs.cohere.com/docs/models)
- Tool use is supported on all current Claude models ("All current models support … tool use") — [Anthropic models overview](https://platform.claude.com/docs/en/about-claude/models/overview)

### Inferences
- With constrained decoding, NeuriRead's "retry x2 then fall back" loop will rarely fire on **JSON validity**. Retries will mostly come from **fidelity checks**: missing key terms, or meaning drift. Fidelity is therefore the real differentiator to test.
- Length limits (e.g. "simplified sentence ≤ N words") are not enforced by Gemini (silently stripped) and not supported by Anthropic. Only xAI enforces `maxLength`. Keep these checks in Python.
- Changing the schema invalidates Anthropic's prompt cache. Use one stable schema per call type to keep cache hits.

### Gaps
- Structured-output support for Mistral, Cohere, Amazon Nova, and Meta Muse was not verified (the Meta page does not mention it).
- The Anthropic and OpenAI structured-output pages were truncated before their full "unsupported keywords" lists and their refusal/max_tokens sections.

---

## 4. Quality evidence: instruction following, faithfulness, simplification, low hallucination

### Takeaway
On general intelligence, Claude Fable 5.2 leads, followed by GPT-6.2 Astra and Gemini 4 Neon. Arena human preference is led by Gemini 4 and Claude Opus/Fable, and GPT-6.x is absent from the top 15. On summarization faithfulness (Vectara HHEM), small OpenAI models and Amazon Nova have the lowest hallucination rates, and Claude Opus 5.5 is around 10%. **No public 2026 benchmark measures meaning-preserving simplification across frontier models**, so NeuriRead must run its own eval.

### Cited Findings
- **Artificial Analysis Intelligence Index**:
  - Claude Fable 5.2 (Max) 65.
  - GPT-6.2 Astra (Max) 62.
  - Gemini 4 Neon (Xhigh) 62.
  - Gemini 4 Carbon (High) 60.
  - Claude Opus 5.5 (Max) 59.
  - GPT-6.2 Sol (Max) 57.
  - Claude Sonnet 5.5 (Max) 55.
  - Gemini 4 Hydrogen (Xhigh) 54.
  - GPT-6.1 Terra (Max) 51.
  - Meta Muse Wonder Full (Max) 50.
  - Claude Haiku 5.5 (Max) 37.
  - Grok 4.7 (Xhigh) 35.
  - GPT-6 Luna (Max) about 28.
  - Cost per task: Fable 5.2 $26.54 vs GPT-6.2 Sol $1.01.
  - [Artificial Analysis leaderboard](https://artificialanalysis.ai/leaderboards/models)
- **IFBench** (out-of-distribution precise instruction following): the top scores visible were Grok 4.3 (Medium) 83.3%, Grok 4.20 0309 (Reasoning) 82.9%, and MiniMax-M3 82.9%. Scores for Claude, GPT, and Gemini were not in the page text — [AA IFBench](https://artificialanalysis.ai/evaluations/ifbench)
- **AA-Omniscience** (knowledge and hallucination):
  - Claude Fable 5.2 (Max) has index 67 and 79% accuracy, the top figures shown.
  - Lowest hallucination rate: Gemini 4 Carbon (Medium) 4% and Gemini 4 Argon (High) 4%.
  - Hallucination rate is defined as "incorrect / (incorrect + partial answers + not attempted)", i.e. how often the model answers wrongly instead of abstaining.
  - [AA-Omniscience](https://artificialanalysis.ai/evaluations/omniscience)
- **Arena text leaderboard (Nov 22 2026)**:
  1. Gemini 4 Carbon (High) 1,527
  2. Gemini 4 Argon 1,520
  3. Gemini 4 Neon 1,512
  4. Meta Muse Wonder (Max) 1,512
  5. Claude Opus 5.5 (High) 1,507
  6. Claude Fable 5 1,504
  8. Claude Fable 5.2 (Max) 1,502
  11. **Gemini 3.8 Flash (High) 1,498**
  - No GPT-6.x model is in the scored top 15.
  - Lower down: Grok 4.1 Thinking #60, Command A #224, Nova 2 Lite #254, Mistral Large 3 #293.
  - [Arena text](https://arena.ai/leaderboard/text)
- **Vectara hallucination leaderboard** (HHEM-2.3, summarization faithfulness; updated Nov 30 2026). Hallucination rate:
  - gpt-5.4-nano 3.1%
  - mistral-large-2411 4.5%
  - nova-2-lite 5.1% and nova-pro 5.1%
  - jamba-mini-2 5.3%
  - gpt-5.4-mini 5.5%
  - **gpt-6-sol 6.5%**
  - gpt-5.4 7.0%
  - gemini-3.1-flash-lite-preview 8.2%
  - **gpt-6-astra 8.7%**
  - command-a 9.3%
  - **claude-opus-5-5 9.9%**
  - gemini-3.1-pro-preview 10.4%
  - **gemini-4-argon 12.1%**
  - gemini-3-flash-preview 13.5%
  - grok-4-1-fast 17.8–19.2%
  - **Not yet listed**: Fable 5.2, Sonnet 5.5, Haiku 5.5, GPT-6.2, Gemini 4 Carbon/Neon/Hydrogen, Gemini 3.8 Flash, and Grok 4.7.
  - [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard)
- **Simplification literature** (no frontier-2026 head-to-head found):
  - LLMs match or beat traditional systems on meaning preservation, with a "trade-off between simplification and semantic preservation" — [arXiv 2502.08281](https://arxiv.org/abs/2502.08281)
  - Common automatic metrics "struggle when overall meaning preservation is high" and may not be sensitive enough for advanced LLMs — [arXiv 2403.04963](https://arxiv.org/pdf/2403.04963)
  - LLM-judge metrics (DEtect) are proposed because SARI, BLEU, and BERTScore capture simplicity and meaning poorly — [arXiv 2510.22212](https://arxiv.org/html/2510.22212v2)
  - A relevant task framing, read by title only: "Evaluating LLMs for Targeted Concept Simplification for Domain-Specific Texts" — [arXiv 2410.20763](https://arxiv.org/pdf/2410.20763)
- OpenAI's GPT-6.2 launch gives only qualitative writing claims (Sol "writes clearly and naturally"; Astra has "less filler") and no IFEval, IFBench, or hallucination numbers — [OpenAI launch post](https://openai.com/index/introducing-gpt-6-2-astra-sol)

### Inferences
- Rankings disagree by benchmark. Vectara (faithfulness to a source when rewriting) favors small OpenAI models and Nova. Omniscience (abstaining instead of fabricating) favors Gemini 4. The intelligence index favors Claude Fable 5.2 and GPT-6.2 Astra. For "every concept and key term must survive", Vectara-style source faithfulness is the closest public proxy, but it covers summarization, not simplification.
- Higher intelligence does not equal higher faithfulness. Vectara shows lower-tier models (gpt-5.4-nano, Nova 2 Lite) hallucinating less than flagships when summarizing. A cheap model may be adequate for sentence-level simplification, with a flagship used for study aids and idiom explanation. This is a hypothesis to test.
- Grok's high IFBench scores pull against its weak Vectara faithfulness (older Grok 4.x fast models at 18–20%). Test Grok 4.7 before trusting either signal.
- Because automatic simplification metrics are unreliable at high meaning preservation, NeuriRead's own fidelity checks (key-term retention, entailment/NLI, human review on a gold set) are the evaluation that matters.

### Gaps
- No IFEval or IFBench scores for the current Claude, GPT-6.x, or Gemini 4 models could be retrieved.
- No Vectara scores yet for most of the newest models.
- No published 2026 benchmark compares frontier models on text simplification, idiom explanation, or accessibility rewriting (autism, ADHD, dyslexia).

---

## 5. Terms of service: is using outputs to train or develop competing models prohibited? (Who can be a distillation teacher?)

### Takeaway
**Anthropic, OpenAI, Google (Gemini API and Vertex), xAI, Cohere, and (apparently) AWS all restrict using outputs to train competing or other models.** The carve-outs are narrow:
- OpenAI allows distillation only into OpenAI-hosted fine-tunes or internal, non-distributed classifiers, and fine-tuning is closed to new users.
- Google allows fine-tuning Google models in its own platform.
- Anthropic allows it only "as expressly approved".
- xAI allows it only if an Order Form permits.

**Mistral's current commercial terms contain no broad ban**, and its flagship is now open-weight. A provider-hosted closed model therefore needs written permission before it can serve as the distillation teacher.

### Cited Findings
- **Anthropic** Commercial Terms (effective June 17 2025), §D.4: "Customer may not and must not attempt to (a) access the Services to build a competing product or service, including to train competing AI models or resell the Services except as expressly approved by Anthropic". §B: Customer "owns its Outputs" and "Anthropic may not train models on Customer Content from Services." — [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms)
- **OpenAI** Services Agreement (effective Jan 1 2026):
  - §3.3(e): Customer will not "use Output to develop artificial intelligence models that compete with OpenAI's products and services", except for a "Permitted Exception".
  - §17 defines Permitted Exception as using Output to "(a) develop artificial intelligence models primarily intended to categorize…" (classifiers or embeddings that are not distributed or commercially offered to third parties), or (b) fine-tuning models through OpenAI's own fine-tuning Services.
  - §4.1: Customer "owns all Output".
  - [OpenAI Services Agreement](https://openai.com/policies/services-agreement/)
- OpenAI "Fine-tuning is closed to new users", so exception (b) may be unavailable to a new organization — [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
- **Google Gemini API** Additional Terms (effective Mar 23 2026): "You may not use the Services to develop models that compete with the Services" — [Gemini API terms](https://aistudio.google.com/docs/terms)
- **Google Cloud / Vertex AI** Service Specific Terms:
  - §17(a): "Customer will not … use an AI/ML Service or Generated Output to develop a similar or competing product or service … This restriction does not apply to Vertex AI Platform so long as Customer does not use a Google Pre-Trained Model."
  - §17(b): Customer will not use output "to: (i) substitute, replace, or circumvent the use of a Google Model … or (ii) create or improve models similar to a Google Model. However, if an AI/ML Service offers the feature of fine-tuning, Customer may use output … to create and use Fine-Tuned Google Models".
  - [Google Cloud Service Specific Terms](https://cloud.google.com/terms/service-terms)
- **xAI**: the primary pages returned HTTP 403.
  - Per search extracts, the May 12 2026 enterprise terms bar using outputs "to train machine learning or AI models". The later SpaceX Super Intelligence LLC version says the customer may not use any output to train foundation models or LLMs unless an Order Form allows it.
  - The enterprise FAQ bars developing a service "similar to or competitive with" its services.
  - [xAI enterprise terms (prior version, via search)](https://x.ai/legal/terms-of-service-enterprise/previous-2026-05-12); [xAI enterprise FAQ (via search)](https://x.ai/legal/enterprise/faq)
- **Mistral** Commercial Terms (effective Sept 25 2026):
  - There is no general ban on training LLMs with outputs.
  - §3.3 bars using outputs "to develop or train any image generation product that competes with a Mistral AI Product".
  - §2.2(e) bars using Output "to reverse engineer the Mistral AI Products".
  - §4.2: Mistral "will not use Customer Data or Outputs to train its artificial intelligence models except" where the customer has not opted out of a product that is opt-in by default.
  - [Mistral Commercial ToS](https://legal.mistral.ai/terms/commercial-terms-of-service)
- **Cohere** Channel Partner Marketplace terms bar using "any Customer Output … for the purpose of building or training a similar or competitive product or service" — [Cohere channel partner ToS (via search)](https://cohere.com/channel-partner-marketplace-tos). The C4AI acceptable use policy bars "generating synthetic data outputs for commercial purposes, including to train … model derivatives" — [Cohere C4AI AUP (via search)](https://docs.cohere.com/docs/c4ai-acceptable-use-policy)
- **AWS (Bedrock / Nova)** Service Terms §50.5, as extracted: "you may not use an AI Service to generate Content for the express purpose of training an AI model or service", "Except where permitted by the AI Service". §50.1 lists Amazon Bedrock and Amazon Nova as AI Services — [AWS Service Terms](https://aws.amazon.com/service-terms/)
- **Meta Muse**: the Model API page states no such restriction but links to a ToS and AUP that were not retrieved — [Meta Model API](https://dev.meta.ai/products/meta-model-api/)

### Inferences
- **Using Claude, GPT, Gemini, Grok, Cohere, or Bedrock outputs to train NeuriRead's own small model is contractually risky without permission.** Whether a narrow "textbook-adaptation" model "competes" is arguable. OpenAI's and Google's wording ("compete with OpenAI's products", "models similar to a Google Model") is broad. xAI's and AWS's wording is even broader, covering any training. Anthropic offers an explicit "expressly approved" route. **Get legal review and written approval before generating the distillation corpus.**
- Practical teacher paths, in order of contractual cleanliness:
  1. An open-weight model with a permissive licence as teacher (Mistral Large 4 under its modified-MIT licence; also Kimi K3.1 Pro and Amazon Ergo, listed as open weights by Artificial Analysis). The licence terms on outputs still need checking.
  2. Mistral's hosted API, whose current commercial terms have no LLM-training ban.
  3. Written approval from Anthropic, or an xAI Order Form permitting training.
  4. In-platform fine-tuning (a Vertex fine-tuned Gemini, or OpenAI fine-tuning if access opens). This keeps the student model locked to that vendor, which defeats the goal of owning a small model.
- If a closed model is still the best PoC performer, it can serve the PoC while a separate, licence-clean teacher generates the training corpus.
- Note on AWS: §50.5 appears to apply to all Bedrock "AI Services", which may include third-party models such as Claude on Bedrock. Confirm this with counsel.

### Gaps
- The current xAI enterprise terms, Cohere SaaS agreement, Meta Muse ToS, and the Mistral Large 4 open-weight licence text were not read directly.
- The AWS §50.5 wording came from a summarizing fetch and needs verbatim confirmation.

---

## 6. Data privacy for education and minors: ZDR, no-training defaults, FERPA/COPPA/GDPR, EU/India residency

### Takeaway
None of the providers train on paid API data by default. Two terms create problems for an under-18 audience:
- **Google's Gemini API and Vertex terms forbid using generative AI in services "directed towards or likely to be accessed by individuals under the age of 18."** This is a potential blocker for Gemini in a school product.
- OpenAI and Mistral require parental consent for minors. Anthropic allows minor-facing products with safeguards.

On residency:
- **EU**: OpenAI offers EU in-region processing. Anthropic's first-party API offers only "us" or "global" inference, so EU or India residency for Claude means going through Bedrock or Google Cloud regional endpoints.
- **India**: OpenAI processes in-region only for gpt-6-luna. Vertex asia-south1 may cover some Gemini Flash models (unconfirmed).

### Cited Findings
- **Anthropic**:
  - No training on customer content (Commercial Terms §B) — [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms)
  - "Conversation content … is not retained by default; the exception is Covered Models, which require 30-day retention". Fable 5.x and Mythos 5.x are Covered Models and are "not available under Legacy ZDR unless expressly authorized". ZDR is available via sales.
  - **The Batch API is not ZDR-eligible ("29-day retention")**. Prompt caching and structured outputs are ZDR-eligible; for structured outputs the schema is cached up to 24h.
  - Flagged content may be retained up to 2 years.
  - [Anthropic API & data retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)
- **Anthropic residency**: `inference_geo` accepts only `"global"` (default) or `"us"`, at a 1.1x price for us. Workspace (storage) geo is "us" only. On Bedrock or Google Cloud (Google-managed), the region comes from the endpoint, and regional endpoints carry a 10% premium — [Anthropic data residency](https://platform.claude.com/docs/en/manage-claude/data-residency); [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- **Anthropic minors**: organizations may build API products for minors (under 18) if they implement safety features, disclose AI use, and accept periodic audits. A child-safety system prompt is offered — [Anthropic minors guidelines (via search)](https://support.claude.com/en/articles/9307344-responsible-use-of-anthropic-s-models-guidelines-for-organizations-serving-minors)
- **OpenAI**:
  - API data is "not used to train or improve OpenAI models" by default. Abuse-monitoring logs are kept "up to 30 days".
  - ZDR and Modified Abuse Monitoring require OpenAI approval. **`/v1/batches` is not ZDR-eligible.**
  - [OpenAI your data](https://developers.openai.com/api/docs/guides/your-data)
- OpenAI §3.3(c) forbids allowing "minors to use OpenAI Services without consent from their parent or guardian". The "End User" definition includes students. A DPA is incorporated (§5.3) — [OpenAI Services Agreement](https://openai.com/policies/services-agreement/)
- OpenAI's under-18 guidance:
  - Comply with COPPA and similar laws.
  - "should not use OpenAI services to process any personal data of children under 13" unless zero data retention is applied first.
  - Age-appropriate filters and disclosures are recommended.
  - OpenAI may audit.
  - [OpenAI under-18 API guidance](https://developers.openai.com/api/docs/guides/safety-checks/under-18-api-guidance)
- **OpenAI residency**:
  - Storage regions: US, EU (EEA and Switzerland), UK, Canada, Singapore, South Korea, Japan, India, Australia, and UAE.
  - Regional **processing**: US and EU. Japan, India, and Australia process in-region only for `gpt-6-luna`. UAE covers limited models.
  - Batch regional processing exists only in US and EU (GPT-6.2 Astra/Sol support US and EU with Batch).
  - Eligibility requires contacting sales, and pricing is +10%.
  - [OpenAI data residency](https://developers.openai.com/api/docs/guides/data-residency)
- **Google Gemini API**:
  - Age: "You must be 18 years of age or older to use the APIs", and you "will not use the Services as part of a website, application, or other service … that is directed towards or is likely to be accessed by individuals under the age of 18."
  - Paid tier: "Google doesn't use your prompts … or responses to improve our products". It "logs prompts and responses for a limited period of time … solely for detecting and preventing violations", and data may be stored in any country.
  - Only Paid Services may be used for users in the EEA, Switzerland, or UK. The free tier uses content to improve products.
  - [Gemini API terms](https://aistudio.google.com/docs/terms); [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- **Google Cloud / Vertex**:
  - §20(d): "Customer will not, and will not allow End Users to, use a Generative AI Service as part of a website, Customer Application, or other online service that is directed towards or is likely to be accessed by individuals under the age of 18."
  - §18: "Google will not use Customer Data to train or fine-tune any AI/ML models without Customer's prior permission".
  - §20(h): prompts and outputs are not stored longer than reasonably necessary.
  - [Google Cloud Service Specific Terms](https://cloud.google.com/terms/service-terms)
- Vertex ML processing occurs in the region where the request is made. Global endpoints give no residency guarantee. asia-south1 (Mumbai) appears for some Gemini Flash models, but the current model list could not be confirmed — [Vertex AI data residency (via search)](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/data-residency)
- **Mistral**:
  - Customers may not include personal data of children under 13 (or the local age of digital consent) and may not "allow minors to use the Mistral AI Products without legally adequate consent from their parent or guardian".
  - API data is not used for training except on opt-in-by-default products where the customer has not opted out. Labs and Preview models may be trained on.
  - Hosting location is not specified in the ToS; it points to the DPA.
  - [Mistral Commercial ToS](https://legal.mistral.ai/terms/commercial-terms-of-service)
- **AWS Bedrock** stores inputs and outputs up to 30 days solely to detect policy violations (§50.12.2). The minors and COPPA clause in §50.4 covers Amazon Lex, not Bedrock — [AWS Service Terms](https://aws.amazon.com/service-terms/)
- **Meta Muse**: standard variants are labelled "Not used to improve our products". `-contributor` variants are "Used to improve our products" — [Meta Model API](https://dev.meta.ai/products/meta-model-api/)

### Inferences
- NeuriRead's pipeline sends **textbook text, not student data**, to the LLM, and outputs are cached and rendered by Python. If no student PII or student prompts ever reach the provider, FERPA and COPPA exposure at the LLM layer is low, and batch's lack of ZDR matters less. Keep it that way architecturally: no student-specific prompts in the PoC.
- Google's under-18 clause is not about data. It concerns the *service* being accessed by minors, so it plausibly applies even to offline pre-generation whose outputs are shown to K-12 students. **Treat Gemini (AI Studio and Vertex) as legally blocked for a minor-facing product until Google confirms otherwise in writing**, e.g. via an education agreement. This is my inference; it needs counsel.
- For EU users or EU-resident data: OpenAI (EU processing, including Batch on GPT-6.2) or Claude on Bedrock or Google Cloud EU regional endpoints. For India: only gpt-6-luna has in-country processing on OpenAI. Claude and Gemini in India depend on Bedrock or Vertex regional availability, which was not confirmed.
- Avoid Anthropic Fable 5.x if ZDR is needed, since it requires 30-day retention. Opus, Sonnet, and Haiku 5.5 can run under ZDR.

### Gaps
- No provider page found explicitly addressing FERPA ("school official" status) or signing student-data privacy agreements. Education-specific DPAs were not researched.
- Whether Google offers an education exception to the under-18 rule (e.g. through Google for Education contracts) was not found.
- Bedrock and Vertex regional availability of Claude 5.5 models in India (ap-south-1 / asia-south1) and the EU was not verified.
- xAI data retention and residency were not retrieved.

---

## 7. Rate limits and batch APIs for processing many textbooks

### Takeaway
Rate limits will not constrain a PoC. Anthropic's lowest standard tier allows 2M input tokens per minute on Opus, Sonnet, and Haiku 5.5, and cached reads do not count. OpenAI's Grow tier allows 40M TPM for Astra, Sol, and Terra. The bigger constraints are **spend caps** (Anthropic Start tier $500/month; OpenAI Build tier $500/month) and **ramp limits** on sudden bursts. Batch APIs (Anthropic, OpenAI, Gemini, all 50% off) suit the one-off-per-section processing model, at the cost of losing ZDR.

### Cited Findings
- **Anthropic rate limits**:
  - Start tier: Opus, Sonnet, and Haiku 5.5 each at 4,000 RPM / 2,000,000 ITPM / 400,000 OTPM. Fable 5.2 at 4,000 / 500,000 / 100,000.
  - Build tier: 10,000 RPM / 5M ITPM / 1M OTPM.
  - Scale tier: 13,000 RPM / 10M ITPM / 2M OTPM.
  - Monthly spend caps: Start $500, Build $1,000, Scale $200,000.
  - "The API's default ITPM rate limits count only uncached input tokens."
  - Ramp limits cap sudden usage growth, but "The Message Batches API isn't subject to ramp limits."
  - Batch limits: Start 200,000 requests in queue (Scale 500,000) and 100,000 requests per batch.
  - [Anthropic rate limits](https://platform.claude.com/docs/en/api/rate-limits)
- **OpenAI tiers**:
  - Free: $100/mo.
  - Build: $5 purchased, $500/mo.
  - Launch: $100 purchased, $5,000/mo.
  - Grow: $500 purchased, $200,000/mo.
  - Astra, Sol, and Terra: Build 5,000 RPM / 1M TPM, Launch 10,000 / 4M, Grow 15,000 / 40M.
  - Luna: Grow 30,000 RPM / 180M TPM.
  - Batch and background work has a per-model queued-token limit (no number published), with 2h and 8h completion windows.
  - [OpenAI rate limits](https://developers.openai.com/api/docs/guides/rate-limits)
- **Gemini Batch**: 50% off, "Target turnaround: 24 hours", and jobs that are not finished within 48h expire. Inline requests are capped at 20MB; a JSONL input file can be up to 2GB. Structured output and context caching are supported in batch — [Gemini Batch API](https://aistudio.google.com/docs/batch-api)
- **xAI**: batch exists, but "Not every model accepts Batch API requests". No batch pricing or rate limits are on the models page — [xAI models](https://docs.grok.com/docs/models)
- **Bedrock**: batch inference at "a 50% lower price compared to on-demand" for select models (including Anthropic, Mistral, and Amazon). The Flex tier is 50% off — [Bedrock pricing (via search)](https://aws.amazon.com/bedrock/pricing/)

### Inferences
- One textbook in the heavy scenario is about 8,500 calls. At Anthropic Start-tier limits (4,000 RPM), that is a few minutes synchronously, or one batch of under 100k requests. Throughput is a non-issue for the PoC. The $500/month Start-tier spend cap would be hit after about 6–7 textbooks on Opus 5.5 at sync prices, or about 13 with batch. Plan a tier increase before scaling.
- Batch plus prompt caching is the cheapest pattern. The trade-off is 29-day retention on Anthropic and no ZDR on OpenAI batches. That is acceptable for textbook text, which is copyrighted content rather than student PII.

### Gaps
- Gemini per-tier RPM/TPM and batch enqueued-token limits are not published on the pages fetched.
- OpenAI per-batch request and file-size limits are not stated on the current rate-limits page.
- xAI, Mistral, Cohere, and Meta rate limits were not retrieved.
