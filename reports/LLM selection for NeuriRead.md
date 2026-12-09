# Prove on Opus, distill from DeepSeek, serve Qwen

As of December 2026, NeuriRead's best lineup is **Claude Opus 5.5 for the proof of concept** (GPT-6.2 Sol a close runner-up), **DeepSeek V4.1-Flash-1017 as the distillation teacher** (Qwen3.5-397B-A17B and GLM-5.3 as co-teachers), and **Qwen3.5-4B as the student** (Qwen3.5-9B if 4B falls short; Granite 4.1 8B as the low-friction alternative). Contracts drive most of these choices more than benchmarks do. Every major closed API bars using its outputs to train a competing model unless the provider gives permission, so the PoC model cannot also be the teacher. Google's Gemini terms ban services likely to be used by under-18s, which rules Gemini out for a school product. Meta's Muse Spark Open and Amazon's Ergo come with under-18 usage policies that would carry over to any student distilled from them. Cost is small at every stage: roughly $37–75 per textbook on Opus 5.5, and an estimated $45–200 for a 200-textbook teacher corpus on DeepSeek. So fidelity is the real selection criterion. Constrained decoding guarantees valid JSON on every candidate. The open risks are dropped terms, meaning drift and over-simplification. Small models are measurably weaker on all three, and one study found distillation increased harmful simplifications. The evidence calls for five concrete plan changes: bf16 LoRA instead of QLoRA for Qwen3.5 bases, confidence routing and best-of-N reranking instead of blind retries, separate JSON fields for added explanations, thinking off by default, and a DPO pass after SFT. No published benchmark measures meaning-preserving simplification for neurodivergent readers on current models, so a three-gate bake-off on NeuriRead's own gold set has to confirm each pick.

| Role | Recommendation | Runners-up | Exclude | Deciding factor |
|---|---|---|---|---|
| 1. PoC frontier API | Claude Opus 5.5 | GPT-6.2 Sol (main rival); Claude Sonnet 5.5 (cheaper); Haiku 5.5 or GPT-6 Luna for sentence calls | Gemini (under-18 clause); Claude Fable 5.2 (cost and retention) | Clearest under-18 contract path plus top-tier quality |
| 2. Open-weights teacher | DeepSeek V4.1-Flash-1017 (MIT) | Qwen3.5-397B-A17B (Apache 2.0) as co-teacher; GLM-5.3 for explanations; Kimi K3.1 Pro as judge only | Muse Spark Open, Amazon Ergo, Llama 4, Qwen3.8-2.4T | Clean licence, lowest cost, thinking can be switched off |
| 3. Student (3–8B) | Qwen3.5-4B, bf16 LoRA | Qwen3.5-9B; Granite 4.1 8B (QLoRA); Gemma 4 E4B (QLoRA) | Gemma 4 12B Unified, Llama 3.x, Nemotron 3 Nano 4B, EXAONE | Best instruction following at its size; vLLM LoRA serving |
| Large serving tier | The teacher itself, on a non-Chinese host or self-hosted | Qwen3.6-35B-A3B self-hosted; the PoC API with outputs kept out of training data | — | Same behaviour the student was trained to imitate |

## Contracts, not benchmarks, pick the proof-of-concept model

The model names in the original brief are a generation or two out of date. The current closed families are **Claude Fable 5.2 / Opus 5.5 / Sonnet 5.5 / Haiku 5.5**, **OpenAI GPT-6.2 Astra / GPT-6.2 Sol / GPT-6.1 Terra / GPT-6 Luna**, and **Google Gemini 4 Carbon / Neon / Hydrogen plus Gemini 3.8 Flash** ([Anthropic models](https://platform.claude.com/docs/en/about-claude/models/overview); [OpenAI pricing](https://developers.openai.com/api/docs/pricing); [Gemini pricing](https://aistudio.google.com/docs/pricing)). Mistral's flagship, Amazon's newest model and AI21's Jamba line are now open-weight, so they belong in the teacher discussion ([Mistral](https://mistral.ai/news/mistral-large-4-oss/); [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models)).

Three contract terms narrow the field before quality matters.

**Google is out for now.** Both the Gemini API and Vertex terms forbid using generative AI in any service "directed towards or likely to be accessed by individuals under the age of 18" ([Gemini API terms](https://aistudio.google.com/docs/terms); [Google Cloud terms §20(d)](https://cloud.google.com/terms/service-terms)). Pre-generating adaptations that school students later read plausibly falls under that clause. Treat Gemini as blocked until Google confirms otherwise in writing.

**OpenAI forbids letting minors use its services without parental consent.** It also says not to process personal data of under-13s unless zero data retention is in place ([OpenAI Services Agreement §3.3(c)](https://openai.com/policies/services-agreement/); [OpenAI under-18 guidance](https://developers.openai.com/api/docs/guides/safety-checks/under-18-api-guidance)).

**Anthropic explicitly allows API products for minors.** The conditions are safety features, disclosure of AI use, and periodic audits ([Anthropic minors guidelines](https://support.claude.com/en/articles/9307344-responsible-use-of-anthropic-s-models-guidelines-for-organizations-serving-minors)).

**The distillation ban is the third constraint.** Anthropic forbids using its services "to train competing AI models … except as expressly approved" ([Anthropic Commercial Terms §D.4](https://www.anthropic.com/legal/commercial-terms)). OpenAI forbids using output "to develop artificial intelligence models that compete". Its carve-outs cover only internal classifiers and OpenAI-hosted fine-tuning, and fine-tuning is "closed to new users" ([OpenAI Services Agreement](https://openai.com/policies/services-agreement/); [OpenAI pricing](https://developers.openai.com/api/docs/pricing)). Google bars output used to "create or improve models similar to a Google Model" ([Google Cloud terms §17](https://cloud.google.com/terms/service-terms)). Whatever wins the PoC, its outputs cannot become student training data without written permission.

| Model | AA Intelligence Index | Arena text (22 Nov) | Vectara hallucination | Cost per textbook, sync (batch) | Under-18 position | Thinking control |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 59 | #5 | 9.9% | $75 ($37) | Allowed with safeguards | Always on; default effort medium |
| GPT-6.2 Sol | 57 | Not in top 15 | 6.5% (GPT-6 Sol, prior version) | $29 ($14) | Parental consent required | Effort configurable |
| Claude Sonnet 5.5 | 55 | — | Not listed | $37 ($19) | Allowed with safeguards | Cannot fully disable |
| Claude Fable 5.2 | 65 | #8 | Not listed | $144 ($72) | Allowed, but 30-day retention | Always on |
| GPT-6.2 Astra | 62 | Not in top 15 | 8.7% (GPT-6 Astra) | $115 ($57) | Parental consent required | Effort configurable |
| Gemini 4 Neon | 62 | #3 | Not listed (Argon 12.1%) | $43 ($22) | **Blocked** | — |
| Claude Haiku 5.5 | 37 | — | Not listed | $2.0 ($1.0) | Allowed with safeguards | Default effort medium |
| GPT-6 Luna | ~28 | — | Not listed | $1.5 ($0.8) | Parental consent required | Effort configurable |

Sources for the table: [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models), [Arena](https://arena.ai/leaderboard/text) and [Vectara](https://github.com/vectara/hallucination-leaderboard). The per-textbook cost column comes from the research notes' own calculation using list prices. It assumes a ~150k-word book, ~8,500 calls, and a 2,000-token cached system prompt, and it **excludes reasoning tokens**.

**Opus 5.5 gets the PoC slot for four reasons.** Anthropic is the only shortlisted provider with a documented under-18 pathway that has no parental-consent precondition, and Opus 5.5 is the strongest Anthropic model that can also run under zero data retention. It sits in the Arena top five. Anthropic itself advises starting "with Claude Opus 5.5 for most workloads" ([Anthropic models](https://platform.claude.com/docs/en/about-claude/models/overview)). Fable 5.x, by contrast, requires 30-day retention ([Anthropic data retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)).

**The strongest case for GPT-6.2 Sol is faithfulness and price.** On Vectara's summarisation-faithfulness leaderboard, the closest public proxy for "rewrite without inventing", the earlier GPT-6 Sol hallucinates 6.5% of the time against Opus 5.5's 9.9%. Sol also costs about 2.5× less per textbook. OpenAI offers EU in-region processing including Batch, while Anthropic's first-party API offers only "us" or "global" inference ([OpenAI data residency](https://developers.openai.com/api/docs/guides/data-residency); [Anthropic data residency](https://platform.claude.com/docs/en/manage-claude/data-residency)). These advantages are real, and Gate 1 below exists to settle the question. If Sol matches Opus on NeuriRead's own fidelity checks, Sol should win.

**Fable 5.2 is not worth its premium.** It costs twice what Opus does and requires 30-day retention. On the entry tier it is also capped at 500k input tokens per minute versus 2M for Opus ([Anthropic rate limits](https://platform.claude.com/docs/en/api/rate-limits)).

**Cheap models deserve a test on sentence calls.** Vectara shows lower-tier models such as gpt-5.4-nano (3.1%) hallucinating *less* than flagships when summarising. So Haiku 5.5 and GPT-6 Luna, at about $1–2 per textbook, belong in the PoC as sentence-tier probes.

Several engineering details matter more than model rank.

**Constrained decoding is stable on both shortlisted providers.** Anthropic's structured outputs are GA and "guarantee schema-compliant responses through constrained decoding" ([Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)). OpenAI constrains every completed, non-refused response to the schema ([OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs)). As a result, NeuriRead's retry loop will fire on fidelity failures, not JSON failures.

**Keep schemas to the common JSON Schema core and keep length checks in Python.** Gemini silently strips `minLength`/`maxLength` and Anthropic supports neither ([Gemini structured output](https://aistudio.google.com/docs/structured-output)).

**Keep one fixed schema per call type.** On Anthropic, changing the output format invalidates the prompt cache.

**Effort level is a test variable.** Thinking is always on for Opus 5.5, and the NeurIPS 2025 paper "When Thinking Fails" found that explicit chain-of-thought "can significantly degrade instruction-following accuracy" ([Li et al., arXiv 2505.11423](https://arxiv.org/abs/2505.11423)). Run Opus at low effort as well as its default.

**Spend caps bite before rate limits.** Anthropic's Start tier caps spend at $500 a month, which is roughly six or seven Opus textbooks at synchronous prices ([Anthropic rate limits](https://platform.claude.com/docs/en/api/rate-limits)). Batch halves the cost but is not ZDR-eligible. That is acceptable as long as only textbook text, never student data, reaches the provider.

## An MIT-licensed DeepSeek should write the training corpus

The closed-API bans push the teacher role onto open weights. The one closed exception is Mistral, whose current commercial terms contain no general LLM-training ban ([Mistral Commercial ToS](https://legal.mistral.ai/terms/commercial-terms-of-service)). But Mistral Large 4 scores only 26 on the Artificial Analysis index, well behind the Chinese leaders ([LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)).

The open-weights field sorts into three licence groups.

**Plain MIT or Apache 2.0 imposes nothing on a distilled student.** This group covers DeepSeek V4.1-Flash, MiMo-V2.6, GLM-5.3-Flash, Qwen3.5-397B, Inkling, Beam and Command A+.

**Custom "MIT-like" licences gate only large model-as-a-service businesses.** This group covers Kimi K3.1 Pro, GLM-5.3, Qwen3.8, Hy4, MiniMax M3 and Mistral Large 4. Kimi's licence, read in primary form, exempts "internal use" and has no clause on training other models with outputs ([Kimi K3.1 Pro LICENSE](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE)). Generating a training corpus internally does not trigger any of these gates.

**Three licences bind the student itself.**
- **Llama 4:** any distributed model trained on Llama outputs must have a name beginning with "Llama" ([Llama 4 LICENSE](https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE)).
- **Muse Spark Open:** a model distilled from its outputs becomes a "Derivative" that must display "Built with Muse Spark Open". It also inherits a use policy saying the model "is not intended for individuals under the age of 18" ([BuildMVPFast](https://www.buildmvpfast.com/blog/meta-muse-spark-open-license-self-host-2026)).
- **Amazon Ergo:** its use policy carries the same under-18 caveat ([Digital Applied](https://www.digitalapplied.com/blog/amazon-ergo-open-weights-price-licence)).

Two caveats apply to this licence picture. First, most late-2026 open-weights licence summaries come from secondary aggregators; only the Kimi, Qwen3.8 and Llama 4 licences were read in primary text. Second, whether distillation creates a legally enforceable "derivative" is unsettled ([OSI discussion](https://discuss.opensource.org/t/distillation-and-oss-licensing/1333)).

| Teacher | Licence | Total / active params | Price per M tokens (in / out) | Thinking off? | Strongest task-relevant evidence | Verdict |
|---|---|---|---|---|---|---|
| DeepSeek V4.1-Flash-1017 | MIT | 552B + 196B Engram / 8–16B | $0.15 / $0.60 | Yes (`reasoning_effort: "none"`) | Top-3 open model on AA and ArtificialWatch indices; 1017 update shortens outputs | **Primary** |
| Qwen3.5-397B-A17B | Apache 2.0 | 397B / 17B | $0.50 / $3.60 | Yes (`enable_thinking: False`) | IFEval 92.6, IFBench 76.5; 201 languages | **Co-teacher** |
| GLM-5.3 | GLM-5.3 Licence (gate >$10B MaaS) | 753B MoE | Conflicting: $0.07–1.40 / $1.40–4.40 | Not documented | EQ-Bench Creative Writing #3 | Explanation writer |
| MiMo-V2.6-Pro | MIT | 1.02T / 42B | $0.43 / $0.87 | Not documented | AA index 46, #1 open model at release | Alternate |
| MiniMax-M3 | minimax-community (>$20M gate) | ~428B / 23B | $0.30 / $1.20 | Not documented | AA IFBench 82.9% | Alternate; verbose |
| Kimi K3.1 Pro | Custom; internal use exempt | 2.8T / 104B | $0.25 / $8.80 | No (default "max") | Highest open AA index (47) | Judge and gold set only |
| Nemotron 3 Ultra | OpenMDW 1.1 | 550B / 55B | $0.50 / $2.15 | Not documented | IFBench ~81.4% | US-origin fallback |

Prices are the OpenRouter snapshot of 30 Nov 2026 ([BenchLM](https://benchlm.ai/hosts/openrouter)). Capability figures come from the [Qwen3.5 card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), [AA IFBench](https://artificialanalysis.ai/evaluations/ifbench), [Digital Applied](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree) and [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/).

**DeepSeek V4.1-Flash-1017 wins on licence, price, controllability and hostability together.** Its weights are MIT-licensed ([TechNode](https://technode.com/2026/10/19/deepseek-releases-v4-1-flash-1017-with-stronger-coding-and-agent-capabilities/)). It ranks in the top three open models across independent indices, and OpenRouter batch pricing is $0.05/$0.15. Thinking turns off with a flag. It fits on a single 8×H200 node with a 614 GB VRAM floor ([vLLM recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)). Estimated generation cost for a 200-textbook corpus (about 130M input and 65M output tokens) is **about $45 without thinking**. The same corpus would cost about $300 on Qwen3.5-397B and more than $1,700 on Kimi K3.1 Pro.

**DeepSeek has three weaknesses to test, not assume away.**
- **Calibration:** the predecessor V4 Pro scored −10 on AA-Omniscience, meaning it gave more confident wrong answers than right ones on closed-book questions ([Artificial Analysis](https://www.artificialanalysis.ai/articles/recent-open-weights-model-launches)). Rewriting with the source in context is a different test, so this needs checking rather than assuming.
- **JSON tooling:** V4.1-Flash wraps tool calls in DSML tags, and its vLLM recipe does not document guided-JSON support ([vLLM recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)).
- **Sovereignty:** it is Chinese-origin. Run it self-hosted or through one of the roughly 30 hosts that serve it on OpenRouter, choosing one outside China. DeepSeek's own API terms were not checked.

**Qwen3.5-397B-A17B should run alongside DeepSeek, not merely behind it.** It has the best documented instruction-following numbers of any open teacher. It covers 201 languages, which matters if Indian-language editions follow. It is Apache 2.0 ([HF card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)). Its Qwen2.5-72B predecessor made fewer simplification errors than GPT-4 in a human error-annotation study (172 vs 211) ([Wu & Arase](https://arxiv.org/html/2403.04963v3)).

As the same family as the recommended student, it also shares the student's chat template and tokenizer. That keeps logit-level distillation open as a later option. This is an inference from the shared family, not a tested result.

**GLM-5.3 earns a specialist role for idiom and implicit-meaning explanations.** It has the strongest independent open-weights writing evidence: #3 on EQ-Bench Creative Writing v3 and #13 on Arena creative writing ([Digital Applied](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree)).

**Kimi K3.1 Pro is the strongest open model but should only judge.** It has no non-thinking mode and output costs $8.80 per million tokens. That makes it a poor bulk generator but a good cross-family judge and filter.

**Licence-clean US-origin fallbacks exist** if institutions object to Chinese-origin models: Nemotron 3 Ultra (OpenMDW), and Inkling or Beam (Apache 2.0).

**Two generation policies follow from the evidence.**

**Generate with thinking off and strip any reasoning traces from training targets.** Reasoning-only teachers such as Kimi K3.1 Pro, Qwen3.8-2.4T and Ergo inflate output cost 3–10× with no shown gain in instruction adherence ([Li et al.](https://arxiv.org/abs/2505.11423)).

**Generate more than one candidate per input and keep the best.** All five top TSAR 2025 simplification systems used at least four LLMs, and the winner reranked up to 120 candidates per input ([TSAR 2025](https://aclanthology.org/2025.tsar-1.8.pdf)). The closest public precedent to NeuriRead, the Steady simplifier, kept only training items on which two labelling LLMs agreed ([HF card](https://huggingface.co/reyanshgupta/steady-simplifier-e2b-v2-GGUF)). Running both DeepSeek and Qwen3.5 and keeping outputs that pass the checker stack under both costs a few hundred dollars and yields cleaner data.

**Re-check the leaderboard at generation time.** MiniMax M4, GLM 5.4 and DeepSeek V4.1-Pro were all announced but not downloadable on 6 December ([AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)).

## Qwen3.5-4B is the student, but trained with bf16 LoRA

**Small models are fine at narrow transformations but lose meaning.** The research supports the distillation plan for narrow, schema-bound transformations and warns about meaning:
- In human error annotation, Llama-3.2-3B scored 1.78 on meaning preservation against GPT-4's 2.66 on a 3-point scale, and produced more repetition and hallucination ([Wu & Arase](https://arxiv.org/html/2403.04963v3)).
- A 1B Llama in TSAR 2025 dropped noticeably on MeaningBERT (0.706 vs about 0.85 for leaders) ([TSAR 2025](https://aclanthology.org/2025.tsar-1.8.pdf)).
- A 2025 study found that distillation **raised automatic scores but increased harmful simplifications**, and that the model's own output probability was a useful signal for flagging them ([Hayakawa et al.](https://arxiv.org/abs/2509.25086)).

**On the positive side,** task-trained Llama models beat GPT-4 on health-text simplification, partly because GPT-4 rewrote the source more aggressively ([arXiv 2401.15043](https://arxiv.org/html/2401.15043)). In LoRA Land, 224 of 310 LoRA fine-tunes beat GPT-4 on narrow tasks ([arXiv 2405.00732](https://arxiv.org/abs/2405.00732)). The implication is that a 4B student is credible for sentence restructuring with protected terms, and that confidence routing is mandatory, not optional.

| Base | Licence | IFEval / IFBench | Languages | Fine-tune recipe and VRAM | vLLM LoRA | Verdict |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | Apache 2.0 | 89.8 / 59.2 | 201; MMMLU 76.1 | **bf16 LoRA, ~10 GB** (QLoRA not recommended) | Yes | **Primary** |
| Qwen3.5-9B | Apache 2.0 | 91.5 / 64.5 | 201; MMMLU 81.2 | bf16 LoRA, ~22 GB | Yes | Escalation |
| Granite 4.1 8B | Apache 2.0 | 87.06 (85.3 reproduced) / — | 12, no Indian languages | Standard QLoRA; plain dense transformer | Yes | Low-friction runner-up |
| Gemma 4 E4B | Apache 2.0 | Not published | 140+ pretraining; MMMLU 76.6 | **QLoRA ~10 GB, recommended by Unsloth** | Yes | Multilingual runner-up |
| Ministral 3 8B | Apache 2.0 | Not published (WildBench 66.8) | Not detailed | Standard dense; base checkpoints available | Yes | Writing-quality alternate |

Sources: [Qwen3.5-9B card](https://huggingface.co/Qwen/Qwen3.5-9B), [Granite 4.1 card](https://huggingface.co/ibm-granite/granite-4.1-8b), [independent Granite reproduction](https://github.com/Abivarma/Granite4-1), [Gemma 4 card](https://gemma.ai/models/gemma-4/model-card/), [Ministral 3 paper](https://arxiv.org/html/2601.08584v1), [Unsloth Qwen3.5](https://unsloth.ai/docs/models/qwen3.5/fine-tune), [Unsloth Gemma 4](https://unsloth.ai/docs/models/gemma-4/train) and [vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models.html).

**Qwen3.5-4B beats every non-Qwen 7–9B model on vendor-reported IFEval.** That is the most relevant public proxy for "follow the schema and keep every term". It is also cheap to serve at high concurrency on a 24 GB card.

**It has five quirks the original plan did not anticipate.**
- **Avoid QLoRA:** Unsloth explicitly advises against it for Qwen3.5 because of "higher-than-normal quantization differences". bf16 LoRA at ~10 GB fits a 16 GB GPU anyway.
- **Thinking is on by default:** render every training example with `enable_thinking=False`, and serve the same way.
- **Version pins:** the model needs transformers v5, and vLLM 0.16.0 did not support it ([Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)).
- **Multimodal loading:** vLLM loads it as a multimodal class, so cap image inputs for a text-only service.
- **Hybrid layers:** its Gated DeltaNet layers mean FP8 or AWQ quantization combined with LoRA needs a smoke test before committing.

**Escalate to Qwen3.5-9B only if the 4B fails Gate 3.** It roughly doubles serving cost and needs a 24 GB-plus training card.

**Granite 4.1 8B is the "boring" hedge.** It is a plain dense transformer on which standard QLoRA, AWQ and FP8 all work. It also scores 68.98 on Arena-Hard ([HF](https://huggingface.co/ibm-granite/granite-4.1-8b)). The cost is weaker knowledge (MMLU-Pro 56) and no Indian languages.

**Gemma 4 E4B is the QLoRA-friendly multilingual hedge.** Unsloth says its "quantization accuracy difference is miniscule" ([Unsloth](https://unsloth.ai/docs/models/gemma-4/train)).

**Several candidates should be avoided:**
- **Gemma 4 12B Unified:** vLLM does not list LoRA support for it.
- **Llama 3.x:** superseded, and carries the "Llama"-prefix naming clause ([Llama 3.2 card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)).
- **Nemotron 3 Nano 4B:** English-only and reasoning-first ([HF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)).
- **EXAONE:** non-commercial or unclear licence.
- **Qwen4-35B-A3B:** released on 3–4 December, with a new 20B n-gram-embedding table that tooling has not caught up with ([heise](https://www.heise.de/en/news/Qwen4-opens-up-Alibaba-releases-model-with-open-weights-11549776.html)).
- **Small MoE models as the student:** Qwen3.5-35B-A3B needs ~74 GB for bf16 LoRA.

**Serve one Qwen3.5 base with several task adapters on vLLM.** Use separate adapters for sentence simplification, idiom explanation and implicit meaning, via `--enable-lora`. Precedent exists for serving 25 adapters from one A100 ([LoRA Land](https://arxiv.org/html/2405.00732v1)).

**Budget for structured-output overhead and measure throughput yourself.** On vLLM 0.23, JSON-schema constraints cut throughput by a factor of 1.05–1.27 ([arXiv 2611.10845](https://arxiv.org/pdf/2611.10845)). No L4 benchmark exists for 2026 small models. The nearest reference is Llama 3.1 8B in FP8 at about 1,200–1,640 tokens/s on an L40S and 5,100–5,800 on an H100 ([Red Hat MLPerf](https://www.redhat.com/en/blog/efficient-and-reproducible-llm-inference-red-hat-mlperf-inference-v51-results)). Measure your own throughput before sizing hardware.

**For the large tier (glossary and section calls, plus fallback), serve the teacher itself.** Run DeepSeek V4.1-Flash on a non-Chinese host or self-host it. Its MIT licence covers production use. And because the student learned to imitate it, a sentence routed upward reads like its neighbours.

**If an 8×H200 node is out of reach and hosted Chinese-origin models are unacceptable, self-host Qwen3.6-35B-A3B** (Apache 2.0). It needs 25–35 GB in FP8. A team that prefers a frontier API in production can route section calls to the PoC winner instead. Those outputs must then be tagged so they never enter a training set.

## Hugging Face's real value sits in the Python checker layer

**The HF simplification checkpoints are the wrong tool for NeuriRead's rewrite.** The Hub's simplification models are mostly 2021–2023 T5 and BART checkpoints trained on Wikipedia, news and lay-summary data. Their references routinely delete content and even insert unsupported statements ([Devaraj et al.](https://arxiv.org/abs/2204.07562)). That directly conflicts with "every concept survives".

**Even the most-downloaded one compresses content.** `pszemraj/long-t5-tglobal-base-sci-simplify` has over a million downloads, but it is a summariser that drops material by design ([HF](https://huggingface.co/pszemraj/long-t5-tglobal-base-sci-simplify)).

**Use these checkpoints only as eval-harness baselines.** Keep-It-Simple and the Simplify-This Flan-T5 set serve that purpose. The Simplify-This paper also gives a useful warning: prompted models "tend to copy inputs" while fine-tuned ones restructure more ([arXiv 2601.05794](https://www.arxiv.org/pdf/2601.05794)). So the student must be checked for under-simplification as well as over-deletion.

**Nothing neurodivergent-specific on the Hub is adoptable.** The dyslexia models there are writing aids, and the autism models are Q&A bots ([HF search](https://huggingface.co/models?search=autis)). NeuriRead's distinctive behaviours have to come from its own prompts, teacher data and expert review.

**HF encoders build the pre-pass that protects terms and flags figurative spans before any LLM call.**
- **Key-term extraction:** GLiNER (Apache 2.0) extracts zero-shot spans with custom labels such as "scientific concept" or "named law" ([HF](https://huggingface.co/urchade/gliner_multi-v2.1)). The KBIR keyphrase tagger (MIT) adds keyphrases ([HF](https://huggingface.co/ml6team/keyphrase-extraction-kbir-inspec)). Together they produce the must-survive list.
- **Metaphor detection:** HiTZ's DeBERTa metaphor tagger (Apache 2.0) flags candidate metaphors ([HF](https://huggingface.co/HiTZ/deberta-base-metaphor-detection-en)).
- **Idiom detection:** train an in-house tagger on `Gooogr/pie_idioms`, which has 57,170 BIO-tagged MAGPIE/PIE instances under CC-BY-4.0 ([HF](https://huggingface.co/datasets/Gooogr/pie_idioms)). Avoid the popular `imranraad/idiom-xlm-roberta`, whose own card reports validation F1 of 0.000 ([HF](https://huggingface.co/imranraad/idiom-xlm-roberta)).

The lexicon matters beyond detection. Studies show larger models handle idioms better ([COLING 2025](https://aclanthology.org/2025.coling-main.580.pdf)), and LLM judges score idiom explanations reliably only when given the reference meaning ([arXiv 2510.23828](https://arxiv.org/pdf/2510.23828)). So pass the lexicon meaning to the small model with each detected idiom, and send novel metaphors to the large tier.

| Check | HF model or tool | Licence | Use and caveat |
|---|---|---|---|
| Unsupported additions | `lytang/MiniCheck-Flan-T5-Large` | MIT | GPT-4-level grounding at "400x lower cost"; scores one sentence at a time ([arXiv 2404.10774](https://arxiv.org/abs/2404.10774)) |
| Unsupported additions (long context, CPU) | `vectara/hallucination_evaluation_model` (HHEM-2.1-Open) | Apache 2.0 | <600 MB RAM, ~1.5 s per 2k tokens on CPU ([HF](https://huggingface.co/vectara/hallucination_evaluation_model)) |
| Dropped concepts | Same checkers run in reverse (source claims vs output), plus DeBERTa-v3 NLI cross-encoders | MIT / Apache 2.0 | No off-the-shelf omission detector exists ([HF](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)) |
| Meaning preservation | `davebulaval/MeaningBERT` v2-large | MIT | r = 0.704 overall but **0.069 on PLABA scientific pairs**; calibrate on own data ([HF](https://huggingface.co/davebulaval/MeaningBERT)) |
| Simplicity | `liamcripwell/sle-base`, `davidheineman/lens-salsa`, textstat | MIT / Apache 2.0 / MIT | LENS-SALSA is reference-free with word-level error tags ([HF](https://huggingface.co/davidheineman/lens-salsa)) |
| Readability | `agentlans/deberta-v3-base-readability-v2` | Apache 2.0 | Grade-level regressor, RMSE 0.50 ([HF](https://huggingface.co/agentlans/deberta-v3-base-readability-v2)) |

**Every license-clean dataset on this list is for evaluation or seeding, not wholesale training.** Existing parallel corpora would teach the student to delete content.
- **Med-EASi** is the most valuable single find. Its edits are labelled as elaboration, insertion or deletion, with UMLS concepts listed per text. That lets NeuriRead test whether its checkers tell legitimate elaboration from hallucination ([HF](https://huggingface.co/datasets/cbasu/Med-EASi)).
- **FLUTE** (AFL-3.0) provides 9,000 figurative NLI items with natural-language explanations ([HF](https://huggingface.co/datasets/ColumbiaNLP/FLUTE)).
- **ASSET** (CC-BY-SA-4.0) suits a sentence-restructuring regression test.
- **Cochrane** and the 2026 arXiv simplification set (both CC-BY-4.0) supply scientific source text ([HF Cochrane](https://huggingface.co/datasets/GEM/cochrane-simplification); [HF arXiv set](https://huggingface.co/datasets/IoakeimE/text_simplification_arXiv_sft)).

**Several resources are licence traps:**
- **Non-commercial:** Bespoke-MiniCheck-7B (CC BY-NC) ([HF](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B)), COMETKiwi (CC-BY-NC-SA), the CLEAR corpus (CC BY-NC-SA) and MUSS (CC-BY-NC).
- **NDA-only:** Newsela, available only to academics under an NDA ([Newsela](https://newsela.com/legal/data)).
- **GPL-3.0:** EASSE, so call it as a separate process rather than linking it ([GitHub](https://github.com/feralvam/easse)).
- **No licence file:** the PIE parallel corpus and IdiomKB, so use them for internal eval only.

## The evidence rewrites seven parts of the plan

| Plan as written | Change | Evidence |
|---|---|---|
| QLoRA for the 3–8B student | bf16 LoRA on Qwen3.5 bases; QLoRA only on Gemma 4 E4B, Granite 4.1 or Ministral 3 | Unsloth warns against Qwen3.5 QLoRA ([Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)) |
| Retry ×2, then fall back to original | Sample N, score, keep best; route low-confidence sentence outputs to the large tier before falling back | TSAR winners reranked candidates; output probability flags harmful simplifications ([Hayakawa](https://arxiv.org/abs/2509.25086)) |
| One rewritten-text field | Separate fields for figurative explanations, implicit meaning and preserved terms, placed before the rewrite | Entailment checkers flag intended additions; reasoning-before-answer key order helps ([Tam et al.](https://aclanthology.org/2024.emnlp-industry.91)) |
| Default model settings | Thinking off or lowest effort; strip reasoning from training targets | CoT degrades instruction following ([Li et al.](https://arxiv.org/abs/2505.11423)) |
| SFT only | SFT, then DPO on pairs where the student dropped a term or meaning | DPO substantially improved Llama 3.1 8B definition completeness ([Ellinger et al.](https://arxiv.org/abs/2507.11981)) |
| Prompt wording | Name each transformation; no "reader is autistic" persona; explain key terms rather than substitute them | Persona prompts mostly change structure ([NDBench](https://arxiv.org/abs/2605.00113)) and trigger stereotyping ([CHI '26](https://arxiv.org/abs/2601.12690)); readers prefer explanation to replacement ([Asthana et al.](https://arxiv.org/abs/2410.20763)) |
| Training-data provenance | Only open-teacher outputs, provenance-tagged; filter with an open-weights judge; two-teacher agreement | Closed-API ToS; Steady's agreement filter |

**The schema change has the largest effect on whether the Python layer works.** NeuriRead *intends* to add content: literal meanings of idioms and stated causal links. An entailment checker will read those additions as hallucinations. Separating them lets each field get its own check. Add a source anchor to each explanation and put the explanations before the rewrite, so the model commits to the meaning first:

```json
{
  "sentence_id": "s-0142",
  "figurative": [{"span": "the powerhouse of the cell", "literal_meaning": "the organelle that produces most of the cell's usable energy (ATP)"}],
  "implicit": [{"anchor": "Therefore", "made_explicit": "Because oxygen is required for this step, ..."}],
  "rewritten": "Mitochondria produce most of the cell's ATP.",
  "terms_kept": ["mitochondria", "ATP"]
}
```

Python then applies a different check to each field:
- **`rewritten`:** bidirectional NLI against the source sentence, so that nothing is added and nothing is lost.
- **`literal_meaning`:** checked against the idiom lexicon or a judge given the reference meaning.
- **`made_explicit`:** must be entailed by the surrounding source paragraph.
- **`terms_kept`:** must equal the protected list, and each term must appear in `rewritten`.

The DFT-GEN dyslexia work, published in July 2026, validates this split from another angle. It protects terminology spans and leaves layout to a deterministic controller, not the LLM ([arXiv 2608.13583](https://arxiv.org/abs/2608.13583)).

**Routing replaces blind retries for the student.** vLLM can sample several candidates in one request and return token log-probabilities. Route a sentence to the large tier when any of these hold:
- mean log-probability falls below a threshold calibrated on the gold set;
- any deterministic check fails;
- the MiniCheck or HHEM score falls below its calibrated threshold.

The large tier gets up to two retries. Only then does Python fall back to the original text.

Log the routing rate as a first-class metric. It is the number that tells NeuriRead whether the student is earning its keep.

## A three-gate bake-off confirms each pick

**All three gates use one gold set.** It should hold 150–300 sentences and 15–30 sections from three to five textbook domains. Stratify it to include:
- idioms and metaphors;
- implicit causal and contrastive links;
- long multi-clause sentences;
- dense terminology;
- numbers, negation and hedging.

Hand-annotate each item with its required key terms, the literal meaning of each figurative expression, and the implicit facts that must become explicit. Hold out 20–30% that is never used for prompt tuning or distillation.

**The harness has five layers.**
- **Layer A (deterministic):** schema validity, term retention, numbers, negation and length ratio.
- **Layer B (meaning):** bidirectional entailment, with the omission rate and the unsupported-addition rate reported separately. PLABA shows both failures occur even with sentence-by-sentence generation ([PLABA lessons](https://arxiv.org/html/2507.14096v2)).
- **Layer C (LLM judge):** one criterion per prompt, because judges blur criteria. In DETECT, judge simplicity and meaning scores correlated 0.82 against 0.25 for humans ([DETECT](https://arxiv.org/html/2510.22212v1)). Calibrate on about 100 human-labelled items and keep only criteria reaching α ≥ 0.67 ([NDBench](https://arxiv.org/abs/2605.00113)).
- **Layer D (descriptive structure):** sentence-structure metrics, recorded but never targeted.
- **Layer E (human review):** expert rating with Wu & Arase's seven error types, plus a small consented pilot with autistic, ADHD and dyslexic students. Use within-subject comprehension questions and perceived load, following the 4,563-participant randomised design of [Guidroz et al.](https://arxiv.org/abs/2505.01980).

**Do not select models on SARI.** In PLABA, fine-tuned systems scored higher on SARI but lower with human raters ([PLABA lessons](https://arxiv.org/html/2507.14096v2)).

| Gate | Stage | Arms | Variables under test | Decision rule (proposed) |
|---|---|---|---|---|
| 1. PoC model | 1 | Opus 5.5, GPT-6.2 Sol, Sonnet 5.5; Haiku 5.5 and GPT-6 Luna on sentence tasks only | Low vs default effort; real cost including thinking tokens | Lowest combined omission + addition rate with 100% term retention after retries; cost breaks ties within confidence intervals |
| 2. Teacher | 3 | DeepSeek V4.1-Flash-1017, Qwen3.5-397B, GLM-5.3, MiMo-V2.6-Pro; Gate 1 winner as eval-only ceiling | Thinking off vs low effort on figurative and implicit items; single teacher vs two-teacher agreement | Cheapest teacher, or teacher pair, within ~3 points of the ceiling on Layers A–B and judge-level on Layer C |
| 3. Student | 4–5 | Qwen3.5-4B (bf16 LoRA), Granite 4.1 8B (QLoRA), Gemma 4 E4B (QLoRA) on identical data; Qwen3.5-9B if needed | SFT vs SFT+DPO; routing thresholds | Student plus routing within ~2 points of the teacher on Layers A–B, with ≤25% of sentences routed up |

The thresholds in the last column are starting proposals, not values from the literature. Calibrate them once the gold set exists.

**Run every configuration at least three times and report confidence intervals.**

**Use judges from outside the family being judged.** For Gates 1 and 2, Kimi K3.1 Pro fits: it is a third family relative to Claude, GPT, DeepSeek and Qwen, and its licence permits internal use. That choice also keeps training-data filtering free of closed-API terms.

**Analyse the student pilot per participant, not only on average.** In eye-tracking work, autistic readers rated text difficulty very differently from one another ([ASSETS 2025 review](https://dl.acm.org/doi/full/10.1145/3663547.3746355)), and customisation is a recurring demand ([TwIPS](https://arxiv.org/abs/2407.17760)).

## Conclusion

Choosing models for NeuriRead turns out to be mostly a contracts problem. The best-scoring models on raw benchmarks are blocked for at least one role: Gemini by its under-18 clause, every closed API by its distillation ban, and Muse and Ergo by use policies that would bind the student. What remains clears every legal constraint at a cost of tens of dollars per book. Model choice also matters less than first appears, because constrained decoding has solved JSON validity everywhere. The real competition is on fidelity, which only NeuriRead's checker stack can measure. So the most durable asset this plan produces is a model-agnostic harness, gold set and checker stack. The open-weights leader changes every month or two, and models announced in early December will likely reshuffle the teacher ranking before Stage 3 starts.

The largest uncertainty is not which model to use but whether any adaptation helps the intended readers. The research contains no study in which autistic, ADHD or dyslexic students rated LLM-adapted academic text, and the only large randomised trial of LLM simplification did not target neurodivergent readers. NeuriRead's student pilot would therefore be new evidence in its own right. It should be designed, consented and analysed with the same care as the model bake-off, because its results, more than any leaderboard, will decide whether Stage 5 should optimise for cost or for quality.
