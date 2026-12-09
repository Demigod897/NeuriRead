# Small open-weights student models (~1B–9B dense, plus small MoE) for NeuriRead QLoRA fine-tuning and vLLM serving: state as of December 2026

Scope reminder: the student handles per-sentence calls (simplify structure, explain idioms/metaphors, make implicit meaning explicit) and returns strict JSON through vLLM structured outputs. It is trained by distillation from a teacher, fine-tuned with LoRA/QLoRA (Unsloth / TRL / Axolotl) and self-hosted. Research date: 2026-12-06. Many 2026 sources are vendor pages or secondary blogs; confidence notes are given inline.

---

## 1. Which small models are current (Dec 2026), and which are superseded?

### Takeaway
The current small-dense frontier is **Qwen3.5 (0.8B/2B/4B/9B, Mar 2026)**, **Gemma 4 (E2B/E4B Apr 2026, 12B Jun 2026)**, **IBM Granite 4.1 (3B/8B, Apr 2026)**, **Mistral Ministral 3 (3B/8B/14B, Dec 2025/Jan 2026)**, **NVIDIA Nemotron 3 Nano 4B (Mar 2026)**, **Ai2 Olmo 3 7B (Dec 2025)** and **LiquidAI LFM2.5**. For small MoE: **Qwen3.5/3.6-35B-A3B**, **Gemma 4 26B-A4B**, **Nemotron 3 Nano 30B-A3.5B**, **LFM2.5-8B-A1B**, gpt-oss-20b, and the days-old **Qwen4-35B-A3B (Dec 3–4, 2026)**. Qwen3, Gemma 3/3n, Llama 3.x, Granite 3.x/4.0, OLMo 2, LFM2 and Falcon 3 are superseded. There is **no Phi-5**, **no 2026 small Llama**, and **no small Qwen3.8 or small dense Qwen4**.

### Cited Findings

**Qwen (Alibaba)**
- Qwen3 family released 2025-04-28: dense 0.6B, 1.7B, 4B, 8B, 14B, 32B; MoE 30B-A3B and 235B-A22B; Apache 2.0. Now **superseded** for small sizes by Qwen3.5. — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen)
- Qwen3.5 open weights first released 2026-02-16 (flagship 397B-A17B). — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen)
- Qwen3.5 small series (0.8B, 2B, 4B, 9B) open-sourced under Apache 2.0 around 2026-03-01/02. Sources differ by a day. — [mean.ceo blog](https://blog.mean.ceo/qwen-3-5-small-model-series-release/); [StableLearn](https://stable-learn.com/en/qwen35-native-multimodal-agent-model/)
- The full Qwen3.5 lineup per Unsloth: 0.8B, 2B, 4B, 9B, 27B, 35B-A3B, 122B-A10B (and 397B-A17B). — [Unsloth Qwen3.5 fine-tune docs](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Qwen3.5-9B architecture: a **hybrid**, not a pure transformer. Its 32 layers alternate Gated DeltaNet (linear attention) blocks with Gated Attention blocks. Context is 262,144 tokens native, extensible to ~1.01M with YaRN. It supports 201 languages/dialects, and a separate **Qwen3.5-9B-Base** exists. — [HF: Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Qwen3.5 small models are natively multimodal in vLLM: the architecture class is `Qwen3_5ForConditionalGeneration`, with no separate text-only class. — [vLLM supported models (dev docs, 2026-12-06)](https://docs.vllm.ai/en/latest/models/supported_models.html)
- Qwen3.6-35B-A3B (small MoE, Apache 2.0) released around mid-April 2026. A 27B variant followed. — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen); [digitalapplied H1 2026 recap](https://www.digitalapplied.com/blog/open-weight-models-h1-2026-retrospective-deepseek-qwen-llama)
- Qwen3.8 (Aug 2026) has **no small open models**. The smallest open one is Qwen3.8-27B (dense, Apache 2.0, 2026-08-14). A "Qwen 3.8-9B" on Medium is a **third-party** (Empero) distillation built on Qwen3.5-9B, not an Alibaba release. — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen); [DEV Community](https://dev.to/roni_das_b1b76c5ee6583027/there-is-no-4b-qwen-38-the-smallest-open-model-is-27b-and-here-is-what-it-took-to-run-it-on-one-5151); [Medium](https://medium.com/data-science-in-your-pocket/qwen-3-8-9b-distilled-qwen-3-8-is-here-6dcbca16a319)
- **Qwen4-35B-A3B** is the first open-weight Qwen4 model, reported 2026-12-03/04. It is a MoE with 35B total / ~3B active, plus another **20B parameters of n-gram embeddings** that can be offloaded to CPU/SSD. It has native 1M context and is Apache 2.0. Alibaba claims it beats Qwen3.8-27B, but heise reports no independent benchmarks. The expected dense Qwen4-27B has not shipped, and HF "Qwen4-27B" repos are third-party uploads. — [heise](https://www.heise.de/en/news/Qwen4-opens-up-Alibaba-releases-model-with-open-weights-11549776.html); [cellcog](https://cellcog.ai/blog/qwen4-35b-a3b/); [BetterClaw](https://www.betterclaw.io/blog/qwen-4-vs-qwen-3-8)

**Google Gemma**
- Gemma 3 released 2025-03-12 (1B, 4B, 12B, 27B; source-available Gemma Terms of Use). Now **superseded** by Gemma 4. — [Wikipedia: Gemma](https://en.wikipedia.org/wiki/Gemma_(language_model))
- Gemma 4 announced 2026-04-02 with E2B, E4B, 26B MoE (~3.8B active) and 31B dense, under **Apache 2.0**. It was trained on 140+ languages and had day-one support in Transformers/TRL, vLLM, SGLang, llama.cpp, Unsloth and others. — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- **Gemma 4 12B** followed on 2026-06-03. It is a "unified multimodal" model that handles image and audio without encoders. — [Wikipedia: Gemma](https://en.wikipedia.org/wiki/Gemma_(language_model)); [ghacks](https://www.ghacks.net/2026/04/06/google-releases-gemma-4-in-four-model-sizes-under-apache-2-0-license/)
- Gemma 4 model card specs:

  | Model | Type | Params | Layers | Context |
  |---|---|---|---|---|
  | E2B | dense | 5.1B with embeddings, 2.3B effective | 35 | 128K |
  | E4B | dense | 8B with embeddings, 4.5B effective | 42 | 128K |
  | 12B Unified | dense, encoder-free | 11.95B | 48 | 256K |
  | 26B A4B | MoE (128 experts, 8 active + 1 shared) | 25.2B total, 3.8B active | 30 | 256K |
  | 31B | dense | 30.7B | 60 | 256K |

  Small models use Per-Layer Embeddings (PLE). Out-of-the-box support covers 35+ languages. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

**Meta Llama**
- Llama 3.2 1B/3B released 2024-09-25. Llama 3.1 8B (2024) is still among the most-downloaded base models. — [HF: Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct); [Wikipedia: Llama](https://en.wikipedia.org/wiki/Llama_(language_model))
- **No new small Llama in 2025–2026.** Llama 4 (2025) had no small sizes. Meta's August 2026 open-weight return is **Muse Glimmer**, a ~30B model, Meta's first under Apache 2.0, that fits under 20 GB at ~4-bit. Meta said it would also open "Muse Spark 1.2". — [the-decoder](https://the-decoder.com/meta-returns-to-open-models-with-zuckerbergs-plan-to-out-copy-china-and-sell-compute-by-auction/); [Fortune](https://fortune.com/2026/08/10/meta-brandishes-open-source-ai-models-again-as-zuckerberg-media-blitz-emphasizes-battle-against-chinese-rivals/); [search summary of the Meta coverage](https://www.phoronix.com/news/Meta-Muse-Glimmer). Glimmer's dense-vs-MoE status and active parameters are unverified (Phoronix and AI Business returned 403).

**Microsoft Phi**
- Phi-4-mini-instruct: 3.8B dense, released Feb 2025, 128K context, MIT license, 23 languages. — [HF: Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)
- **No official Phi-5 exists.** Third-party "Phi-5 14B" pages rest on speculative pre-release info. The newest Phi releases are Phi-4-reasoning-vision-15B (reported 2026-03-04) and Phi-Ground-Any-4B (GUI grounding, May 2026). Microsoft's newer work has moved to the MAI brand. — [Wikipedia: Phi](https://en.wikipedia.org/wiki/Phi_(language_model)); [nhimg Microsoft guide](https://nhimg.org/microsoft-mai-and-phi-llm-models-guide); [Spheron (speculative Phi-5)](https://www.spheron.network/blog/deploy-phi-5-gpu-cloud/)

**Mistral**
- **Ministral 3** comes in 3B, 8B and 14B, each in **base, instruct and reasoning** variants, all Apache 2.0 and with image understanding. The models were produced by "Cascade Distillation" (pruning plus distillation) from Mistral Small 3.1. Context is up to 256K (128K for reasoning variants), and a frozen 410M Pixtral ViT is attached. The arXiv paper is dated 2026-01-13. The older Ministral 8B (2410) is **superseded**. — [Mistral 3 announcement](https://mistral.ai/news/mistral-3); [arXiv 2601.08584](https://arxiv.org/html/2601.08584v1)

**IBM Granite**
- **Granite 4.1** released 2026-04-29 (Apache 2.0): 3B, 8B and 30B **dense** decoder-only transformers (GQA, RoPE, SwiGLU; no Mamba), each with a base model. — [HF: granite-4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b)
- Context length conflict: the HF card says 131,072 tokens for the 8B. Secondary reviews say 128K for the 3B and 512K for the 8B/30B. — [HF card](https://huggingface.co/ibm-granite/granite-4.1-8b); contradicted by [tinyweights](https://tinyweights.dev/posts/run-ibm-granite-4-1-locally/)
- Independent coverage reports the Granite 4.1 8B matching or beating the prior Granite 4.0-H-Small (32B MoE). Granite 4.0 and 3.x are **superseded**. — [NYU RITS](https://rits.shanghai.nyu.edu/ai/ibm-releases-granite-4-1-dense-8b-matches-prior-32b-moe-flagship/)

**NVIDIA Nemotron**
- **Nemotron 3 Nano 4B** was published on HF 2026-03-16. It is a hybrid Mamba-2/Transformer with only 4 attention layers and 262K context, compressed from Nemotron-Nano-9B-v2 with the "Nemotron Elastic" framework. Reasoning is on by default. **Supported language: English only**; post-training data includes several European and Asian languages, but none are supported. No standalone 4B base model is listed. — [HF: NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
- The Nemotron 3 Nano family also includes a 30B-total / ~3.5B-active MoE. Nemotron Nano 9B v2 is the predecessor. — [HF blog: Nemotron 3 Nano](https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models); [Second Talent](https://www.secondtalent.com/resources/every-nemotron-ai-model-explained-compared/)

**Ai2 OLMo**
- **Olmo 3** comes in 7B and 32B, with Instruct and Think variants. The paper is arXiv 2512.13961 (2025-12-15). Data cutoff is Dec 2024. It is Apache 2.0 but "intended for research and educational use" under Ai2's Responsible Use Guidelines. OLMo 2 is **superseded**. — [HF: Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)

**LiquidAI LFM**
- LFM2.5-1.2B-Instruct is dated 2026-01-20 (OpenRouter id). LFM2.5-8B-A1B is a MoE with 8.3B total / 1.5B active, released around 2026-05-28. Both are under the LFM Open License v1.0 / "LFM 1.0 License". LFM2 is **superseded**. — [OpenRouter](https://openrouter.ai/liquid/lfm-2.5-1.2b-instruct-20260120); [MarkTechPost](https://www.marktechpost.com/2026/05/28/liquid-ai-releases-lfm2-5-8b-a1b-an-on-device-moe-model-with-8-3b-total-and-1-5b-active-parameters/); [HF: LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-1-2b/)

**OpenAI gpt-oss-20b**
- gpt-oss-20b uses OpenAI's "Harmony" format for conversations, reasoning and tool calls, with `reasoning_effort` set to low/medium/high. — [Unsloth gpt-oss docs](https://docs.unsloth.ai/new/gpt-oss-how-to-run-and-fine-tune); [Unsloth blog](https://unsloth.ai/blog/gpt-oss)

**LG EXAONE**
- EXAONE 4.0 (32B and 1.2B, hybrid reasoning) was released 2025-07-15. EXAONE 4.5 33B is listed as CC-BY-NC-SA 4.0. — [HF: EXAONE-4.0-1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B); [Artificial Analysis](https://artificialanalysis.ai/models/exaone-4-0-1-2b); [localclaw list](https://localclaw.io/llm-list)

**TII Falcon / Swiss AI Apertus**
- Falcon-H1R 7B is listed under the TII Falcon-LLM License 2.0, which is Apache-based but not plain Apache. Apertus 8B is listed as Apache 2.0. Both claims come from aggregators and were not confirmed on official cards. — [localclaw list](https://localclaw.io/llm-list); [bestllmfor catalog](https://bestllmfor.com/catalog/)

**Sarvam (Indian languages)**
- Sarvam-30B and Sarvam-105B were announced 2026-02-18 at the India AI Impact Summit. They cover 22 scheduled Indian languages across 12 scripts with a custom tokenizer. Sarvam-30B is Apache 2.0 on HF. Third-party trackers list the weights date as 2026-03-06. — [TechCrunch](https://techcrunch.com/2026/02/18/indian-ai-lab-sarvams-new-models-are-a-major-bet-on-the-viability-of-open-source-ai/); [Sarvam blog](https://www.sarvam.ai/blogs/sarvam-30b-105b); [HF: sarvam-30b](https://huggingface.co/sarvamai/sarvam-30b); [llm-stats](https://llm-stats.com/models/sarvam-30b)
- Sarvam-30B architecture conflicts across sources. One says MoE with 32B total / 2.4B active; context is reported as 32K by one source and 128K by apxml. Developers report adoption friction from missing tooling and deployment formats. — [Business Today](https://www.businesstoday.in/tech-today/story/sarvam-ai-launches-30b-and-105b-open-source-models-516729-2026-02-18); [apxml](https://apxml.com/models/sarvam-30b); [Inc42](https://inc42.com/features/sarvam-ai-open-source-bet-faces-early-adoption-hurdles/)

**Third-party "best small LLM" roundups**
- Qwen3.5-9B is most often the top pick under 10B, with Granite 4.x 8B and Gemma 4 E4B as the usual alternatives. Phi-4-mini is the low-resource pick and Llama 3.1 8B is cited for its community fine-tunes. These are low-rigor blogs with mixed benchmark sets. — [SiliconFlow](https://www.siliconflow.com/articles/best-small-llms-under-10b-parameters); [tinyweights](https://tinyweights.dev/posts/best-small-language-models-2026/); [vdf.ai](https://vdf.ai/blog/best-small-language-models/)

### Inferences
- Status of each family as of Dec 2026:

  | Status | Models |
  |---|---|
  | **Current** | Qwen3.5-0.8B/2B/4B/9B; Gemma 4 E2B/E4B/12B; Granite 4.1 3B/8B; Ministral 3 3B/8B (14B just above range); Nemotron 3 Nano 4B; Olmo 3 7B; LFM2.5-1.2B; Phi-4-mini (newest small Phi, but 22 months old) |
  | **Current small MoE** | Qwen3.6-35B-A3B (Qwen3.5-35B-A3B is superseded by it); Qwen4-35B-A3B (days old, tooling unproven); Gemma 4 26B-A4B; Nemotron 3 Nano 30B-A3.5B; LFM2.5-8B-A1B; gpt-oss-20b |
  | **Superseded/legacy** | Qwen3 0.6B–8B and Qwen3-30B-A3B; Gemma 3/3n; Llama 3.1 8B / 3.2 3B (no successor, but still the most mature ecosystem); Ministral 8B-2410; Granite 3.x/4.0; OLMo 2; LFM2; Falcon 3; EXAONE 3.5; Nemotron Nano 9B v2 |
- Qwen4-35B-A3B's extra 20B n-gram-embedding table is a new architecture. Expect a lag before stable vLLM, Unsloth and PEFT support. It is not a safe Dec 2026 production base, but worth re-checking in Q1 2027.

### Gaps
- I did not re-verify release dates or specs for SmolLM3 (believed July 2025, 3B, Apache 2.0), Falcon-H1/H1R, Apertus 8B, Granite 4.0-H-Tiny/Micro, the DeepSeek-R1 distills (Jan 2025), Gemma 3n or Gemma 3 270M. Treat those as unverified.
- The exact Qwen3.5-35B-A3B release date (secondary sources say ~2026-02-24) and Qwen3.6-35B-A3B benchmarks could not be confirmed (the Qwen blog returned only a title).
- Muse Glimmer's architecture (dense or MoE, active parameters) is unverified.
- Sarvam: no small (<10B) 2026 model was found. Sarvam-1 (2B, 2024) and Sarvam-M (24B) were not re-checked.
- "Inkling 2 Mini" (mentioned in passing by heise) was not researched.

---

## 2. License per model: commercial use, restrictions, naming

### Takeaway
Most 2026 small models are plain **Apache 2.0**: Qwen3.5, Qwen3.6/Qwen4 MoE, Gemma 4 (a change from Gemma 3's custom terms), Ministral 3, Granite 4.1, Olmo 3, Sarvam-30B and Muse Glimmer. Phi-4-mini is MIT. The restrictive or bespoke licenses are **Llama 3.x** (attribution, "Llama" name prefix on derivatives, 700M MAU cap), **NVIDIA Nemotron Open Model License**, **LFM Open License**, **Falcon-LLM License** and **EXAONE**, which is non-commercial or ambiguous.

### Cited Findings
- **Qwen3.5 (all small sizes):** Apache 2.0. — [HF: Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- **Qwen3.6-35B-A3B:** Apache 2.0. **Qwen4-35B-A3B:** Apache 2.0. The large Qwen3.8-2.4T-A95B instead uses a Qwen license requiring a commercial license above US$50M annual revenue, which does not apply to the small models. — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen); [heise](https://www.heise.de/en/news/Qwen4-opens-up-Alibaba-releases-model-with-open-weights-11549776.html)
- **Gemma 4:** Apache 2.0, "commercially permissive". Gemma 3 and earlier used the source-available Gemma Terms of Use. — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/); [Wikipedia: Gemma](https://en.wikipedia.org/wiki/Gemma_(language_model))
- **Ministral 3:** Apache 2.0 for all sizes and variants. — [arXiv 2601.08584](https://arxiv.org/html/2601.08584v1)
- **Granite 4.1:** Apache 2.0. — [HF: granite-4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b)
- **Olmo 3 7B:** Apache 2.0, plus "intended for research and educational use" under Ai2 Responsible Use Guidelines. — [HF: Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)
- **Phi-4-mini:** MIT. — [HF: Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)
- **Llama 3.2 Community License:**
  - Licensees above 700M MAU must ask Meta for a license.
  - Products must display "Built with Llama".
  - If Llama outputs are used to create, train or fine-tune a distributed model, **its name must begin with "Llama"**.
  - Distributions must include a Notice file.
  - Multimodal rights are excluded for EU-domiciled entities.
  - — [HF: Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
- **Nemotron 3 Nano 4B:** NVIDIA Nemotron Open Model License, "ready for commercial use". Sources disagree on the license name and on whether the grant is revocable; Nano 9B v2 used the older NVIDIA Open Model License Agreement. — [HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16); [anchorterminal review](https://www.anchorterminal.com/tools/nemotron-3-nano-4b); [innFactory](https://innfactory.ai/en/ai-models/nvidia-nemotron/)
- **LFM2.5:** LFM Open License v1.0 / "LFM 1.0 License". An HF community discussion asks for clarification of its terms. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-1-2b/); [HF discussion](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/discussions/26)
- **EXAONE 4.0 1.2B:** Artificial Analysis lists "EXAONE AI Model License Agreement 1.2 – NC", with commercial use needing a separate agreement. The HF pages mention "updated, more flexible licensing terms". The two conflict. — [Artificial Analysis](https://artificialanalysis.ai/models/exaone-4-0-1-2b); [HF: EXAONE-4.0-1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B)
- **Falcon-H1R 7B:** Falcon-LLM License 2.0 (Apache-based custom). **Apertus 8B:** Apache 2.0. Both are aggregator-only claims. — [localclaw](https://localclaw.io/llm-list)
- **Sarvam-30B:** Apache 2.0. — [HF: sarvam-30b](https://huggingface.co/sarvamai/sarvam-30b)
- **Muse Glimmer:** Apache 2.0, Meta's first. — [the-decoder](https://the-decoder.com/meta-returns-to-open-models-with-zuckerbergs-plan-to-out-copy-china-and-sell-compute-by-auction/)

### Inferences
- For a commercial education product, the Apache/MIT group (Qwen3.5, Gemma 4, Granite 4.1, Ministral 3, Olmo 3, Phi-4-mini) has no naming or attribution obligations beyond standard Apache NOTICE handling.
- Llama's naming clause applies to *distributed* derivative models. If NeuriRead only self-hosts, the clause may not bite, but "Built with Llama" attribution would still apply to the product. This is a legal question for counsel.
- EXAONE should be excluded unless the license is clarified. Nemotron and LFM need legal review before production use.

### Gaps
- gpt-oss-20b's license (widely known as Apache 2.0 with a usage policy) was not re-verified in this session.
- Full LFM Open License terms (revenue threshold) and full Nemotron Open Model License text were not read.
- I did not check whether the teacher model's API terms permit using its outputs to train a student. This is critical for any distillation and out of scope here.

---

## 3. Benchmarks relevant to the task (instruction following, writing, knowledge, multilingual incl. Indian languages)

### Takeaway
On vendor-reported numbers, **Qwen3.5-9B / 4B lead every relevant metric at their size**:

| Model | IFEval | IFBench | MMLU-Pro | MMMLU |
|---|---|---|---|---|
| Qwen3.5-9B | 91.5 | 64.5 | 82.5 | 81.2 |
| Qwen3.5-4B | 89.8 | 59.2 | 79.1 | 76.1 |

Next on IFEval are **Granite 4.1 8B (87.06)**, Nemotron 3 Nano 4B (82.8 prompt / 88 instruction, reasoning off), Olmo 3 7B (85.6) and Granite 4.1 3B (82.3). Legacy Llama 3.1 8B scores 80.4 and Llama 3.2 3B scores 77.4. Gemma 4 does not publish IFEval but is strong on multilingual knowledge (E4B MMMLU 76.6; 12B 83.4). No standard benchmark directly measures the NeuriRead task, faithful sentence-level simplification. Writing proxies (Arena-Hard, WildBench, AlpacaEval) favour Ministral 3 and Granite 4.1 8B.

### Cited Findings

**Qwen3.5-9B vs Qwen3.5-4B (official card)**

| Benchmark | 9B | 4B |
|---|---|---|
| IFEval | 91.5 | 89.8 |
| IFBench | 64.5 | 59.2 |
| MMLU-Pro | 82.5 | 79.1 |
| MMLU-Redux | 91.1 | 88.8 |
| GPQA-Diamond | 81.7 | 76.2 |
| MMMLU | 81.2 | 76.1 |
| MMLU-ProX (29 languages) | 76.3 | 71.5 |
| INCLUDE | 75.6 | 71.0 |
| WMT24++ (55 languages) | 72.6 | 66.6 |

These are probably thinking-mode scores; the mode is not stated. — [HF: Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)

**Gemma 4 (instruction-tuned)**

| Benchmark | E2B | E4B | 12B | 26B-A4B | Gemma 3 27B |
|---|---|---|---|---|---|
| MMLU-Pro | 60.0 | 69.4 | 77.2 | 82.6 | 67.6 |
| MMMLU | 67.4 | 76.6 | 83.4 | 86.3 | 70.7 |
| GPQA-Diamond | 43.4 | 58.6 | 78.8 | 82.3 | — |

IFEval, MMLU and Global-MMLU are not reported. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

**Granite 4.1 (instruct)**

| Benchmark | 3B | 8B |
|---|---|---|
| IFEval avg | 82.30 | 87.06 |
| MMLU | 67.02 | 73.84 |
| MMLU-Pro | 49.83 | 55.99 |
| AlpacaEval 2.0 | 38.57 | 50.08 |
| Arena-Hard | 37.80 | 68.98 |
| MMMLU | 57.61 | 64.84 |
| INCLUDE | 52.05 | 58.89 |
| BFCL v3 | 60.80 | 68.27 |

— [HF: granite-4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b)
- An independent reproduction measured Granite 4.1 8B IFEval at 85.3% vs IBM's 87.06% (1,024-token cap). A mirror card shows 85.87. — [GitHub Abivarma/Granite4-1](https://github.com/Abivarma/Granite4-1)

**Nemotron 3 Nano 4B**
- Reasoning off: IFEval prompt 82.8 / instruction 88.0; IFBench 43.2/44.2; HaluEval 62.2; EQ-Bench3 63.2; RULER-128k 91.1.
- Reasoning on: IFEval 87.9/92.0, GPQA 53.2.
- No MMLU-Pro or multilingual results; English-only support.
- — [HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)

**Olmo 3 7B Instruct (Ai2 comparison table)**

| Model | IFEval | MMLU | AlpacaEval 2 LC |
|---|---|---|---|
| Olmo 3 7B Instruct | 85.6 | 69.1 | 40.9 |
| Qwen3 8B (no reasoning) | 86.3 | 80.4 | 49.8 |
| Qwen3-VL-8B-Instruct | 87.8 | 83.6 | 73.5 |
| Granite 3.3 8B | 77.5 | — | — |

— [HF: Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)

**Ministral 3 instruct (Mistral paper, Table 4)**

| Model | Arena Hard | WildBench | MM-MTBench |
|---|---|---|---|
| Ministral 3 8B | 50.9 | 66.8 | 80.8 |
| Qwen3-VL-8B | 52.8 | 66.3 | — |
| Ministral 3 3B | 30.5 | 56.8 | 78.3 |
| Qwen3-VL-4B | 43.8 | 56.8 | — |
| Gemma 3 4B | 31.8 | 49.1 | — |
| Ministral 3 14B | 55.1 | 68.5 | — |

No IFEval, MMLU or MMLU-Pro reported for the instruct models. — [arXiv 2601.08584](https://arxiv.org/html/2601.08584v1)

**Phi-4-mini**

| Model | MMLU | MMLU-Pro | Multilingual MMLU |
|---|---|---|---|
| Phi-4-mini | 67.3 | 52.8 | 49.3 |
| Qwen2.5-7B | 72.6 | — | 64.4 |
| Llama-3.1-8B | 68.1 | 44.0 | — |

No IFEval reported. — [HF: Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)

**Llama (instruct)**

| Model | MMLU | IFEval | MGSM |
|---|---|---|---|
| Llama 3.2 1B | 49.3 | 59.5 | — |
| Llama 3.2 3B | 63.4 | 77.4 | 58.2 |
| Llama 3.1 8B | 69.4 | 80.4 | 68.9 |

Official languages include **Hindi** (plus English, German, French, Italian, Portuguese, Spanish, Thai). — [HF: Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)

**EXAONE 4.0 1.2B vs SmolLM3**
- A third-party copy of a comparison table gives IFEval 83.7 for EXAONE 4.0 1.2B vs 83.4 for SmolLM3. Unverified against LG's README. — [search result, HF mirror](https://huggingface.co/solnoman/michelltest)

**Language coverage**
- Qwen3.5: 201 languages. — [HF: Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Gemma 4: pretrained on 140+ languages, 35+ supported out of the box. — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Granite 4.1: 12 languages (EN, DE, ES, FR, JA, PT, AR, CS, IT, KO, NL, ZH), **no Indian languages**. — [HF: granite-4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b)
- Nemotron 3 Nano 4B: English only. — [HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
- Sarvam-30B/105B: 22 Indian languages. — [TechCrunch](https://techcrunch.com/2026/02/18/indian-ai-lab-sarvams-new-models-are-a-major-bet-on-the-viability-of-open-source-ai/)

### Inferences
- For English-first sentence rewriting with strict format adherence, IFEval/IFBench is the most relevant public proxy. Qwen3.5-4B (89.8) beats every 7–9B non-Qwen model listed, so a 4B Qwen3.5 student is a credible starting point.
- If Indian-language output (Hindi, Tamil, etc.) is a near-term requirement, Qwen3.5 (201 languages, best MMMLU/INCLUDE) and Gemma 4 (140+ pretrain languages) are the only small, permissive, well-tooled options. Granite 4.1 and Nemotron 4B would need heavy multilingual distillation. Sarvam has the best Indic focus, but its open models are 30B/105B MoE with immature tooling.
- Vendor MMLU-type scores matter less than **meaning preservation**, and there is no public benchmark for that. NeuriRead must build its own held-out eval: concept/key-term retention, JSON validity, and readability delta, judged by the teacher.

### Gaps
- No Gemma 4 IFEval or IFBench figures were found.
- No Indic-specific benchmark (e.g. IndicXTREME, MILU) results were found for the small models.
- No text-simplification benchmark (SARI on ASSET/Newsela, meaning preservation) results were found for any 2026 small model.
- Qwen3.5 scores in non-thinking mode (the mode NeuriRead would use) were not separately reported in what I read.

---

## 4. Fine-tuning ecosystem: Unsloth support, QLoRA VRAM, quirks, base vs instruct

### Takeaway
All leading candidates have Unsloth support, but **Unsloth explicitly does NOT recommend QLoRA (4-bit) for Qwen3.5**, dense or MoE, because of higher-than-normal quantization error. bf16 LoRA then needs about **10 GB for 4B and 22 GB for 9B**, so the 9B only just fits a 24 GB card. Gemma 4 E4B QLoRA (~10 GB) is recommended by Unsloth. gpt-oss-20b QLoRA fits about 14–16 GB. Small MoE fine-tuning is expensive: Qwen3.5-35B-A3B bf16 LoRA needs about 74 GB, Gemma 4 26B-A4B LoRA needs more than 40 GB, and QLoRA is not recommended for MoE. The main quirks are thinking tokens and chat templates.

### Cited Findings

**Qwen3.5 (Unsloth)**
- bf16 LoRA VRAM:

  | Model | bf16 LoRA VRAM |
  |---|---|
  | 0.8B | ~3 GB |
  | 2B | ~5 GB |
  | 4B | ~10 GB |
  | 9B | ~22 GB |
  | 27B | ~56 GB |
  | 35B-A3B | ~74 GB |
  | 122B-A10B | ~256 GB |

  Full fine-tuning uses about 4x more VRAM. — [Unsloth Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- **QLoRA (4-bit) is not recommended** for dense or MoE Qwen3.5 because of "higher-than-normal quantization differences"; MoE also hits bitsandbytes limitations, so use bf16. — [Unsloth Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- To preserve reasoning, mix in at least 75% reasoning-style examples. — [Unsloth Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Requires transformers v5. Custom Mamba/Triton kernels make training start slowly (especially on T4). vLLM 0.16.0 did not support Qwen3.5 at the time. — [Unsloth Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Vision layers can be frozen with `finetune_vision_layers=False` in `FastVisionModel.get_peft_model`. MoE router fine-tuning is disabled by default. — [Unsloth Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- The most common cause of degraded exported models is a wrong chat template or EOS token. — [Unsloth Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Thinking is the **default** in Qwen3.5. Disable it with `chat_template_kwargs: {"enable_thinking": False}`. The Qwen3 `/think` and `/nothink` soft switches are **not** supported. — [HF: Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)

**Gemma 4 (Unsloth)**
- E2B trains on 8 GB and E4B on 10 GB. The German page says E4B LoRA needs 17 GB; the discrepancy is likely QLoRA vs LoRA.
- Unsloth recommends **QLoRA on E4B over LoRA on E2B** ("quantization accuracy difference is miniscule").
- 31B QLoRA needs about 22 GB; 26B-A4B LoRA needs more than 40 GB.
- Unsloth claims about 1.5x faster training and about 60% less VRAM than FA2 setups.
- — [Unsloth Gemma 4 train](https://unsloth.ai/docs/models/gemma-4/train); [German version](https://unsloth.ai/docs/de/modelle/gemma-4/train)
- No 12B training VRAM figure was found.

**Gemma 4 thinking format**
- Thinking is enabled by a `<|think|>` token in the system prompt. Output format is `<|channel>thought\n...<channel|>answer`.
- When thinking is off, **models other than E2B/E4B still emit an empty thought block**.
- Recommended sampling: temp 1.0, top_p 0.95, top_k 64.
- — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- The 12B Unified encoder-free design lets "the entire model be fine-tuned in one pass". — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

**gpt-oss-20b (Unsloth)**
- QLoRA ~14 GB (16 GB recommended); bf16 LoRA ~44 GB.
- QLoRA needs Unsloth's linearized checkpoint.
- Training data must be Harmony-formatted (`encode_conversations_with_harmony`, default reasoning_effort "medium").
- — [Unsloth gpt-oss tutorial](https://docs.unsloth.ai/new/gpt-oss-how-to-run-and-fine-tune/tutorial-how-to-fine-tune-gpt-oss)

**Nemotron 3 Nano 4B**
- Reasoning defaults to on and is switched off with `enable_thinking=False`; turning it off "slightly reduces accuracy on harder prompts".
- The HF tree lists 21 adapters and 68 fine-tunes.
- No 4B base model.
- — [HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)

**Base vs instruct availability**
- Base models exist for:
  - Qwen3.5-9B-Base — [HF](https://huggingface.co/Qwen/Qwen3.5-9B)
  - Granite-4.1-8B-Base — [HF](https://huggingface.co/ibm-granite/granite-4.1-8b)
  - Ministral 3 base variants at every size — [Mistral](https://mistral.ai/news/mistral-3)
- No standalone base for Nemotron 3 Nano 4B. — [HF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)

### Inferences
- **Hardware fit for a NeuriRead student:**
  - Qwen3.5-4B (bf16 LoRA ~10 GB) and Gemma 4 E4B (QLoRA ~10 GB) train on a single 16 GB GPU.
  - Qwen3.5-9B (bf16 LoRA ~22 GB) needs a 24 GB card at minimum, realistically an L40S/A6000/A100 for comfortable sequence lengths and batch sizes.
  - Granite 4.1 8B and Ministral 3 8B are standard dense transformers, so ordinary QLoRA should fit 8B in about 10–14 GB on 16–24 GB GPUs. This is inferred from architecture; no doc figure was found.
- **Base vs instruct:** For a narrow JSON-output task with a few thousand to tens of thousands of distilled examples, LoRA on the **instruct** checkpoint, with thinking disabled and non-thinking examples only, is the lower-risk default. It keeps general instruction following and the chat template. Base checkpoints are only worth it with a very large distilled set.
- **Thinking tokens:**
  - Train and serve consistently in non-thinking mode.
  - For Qwen3.5, render training data with `enable_thinking=False` so the template's empty think handling matches inference.
  - For Gemma 4 12B/26B/31B, the empty thought block emitted in non-thinking mode must be accounted for in the training template and in structured-output parsing.
  - E2B/E4B avoid this issue.
  - The 75%-reasoning advice is for preserving reasoning and does not apply if reasoning is deliberately dropped. A per-sentence rewrite does not need reasoning traces, and they would multiply cost.
- Hybrid architectures add training friction relative to vanilla transformers: Qwen3.5's Gated DeltaNet, Nemotron's Mamba-2 and Gemma 4's PLE. Expect slower kernel compile, fewer third-party recipes and more version pinning. Granite 4.1 8B and Ministral 3 8B are the "boring/easy" dense options.

### Gaps
- No official Unsloth VRAM tables were found for Granite 4.1, Ministral 3, Olmo 3, Nemotron 3 Nano 4B or LFM2.5.
- Axolotl/TRL support status for Qwen3.5 hybrid layers and the Gemma 4 12B Unified model was not checked.
- No source quantified the Qwen3.5 QLoRA quality loss; Unsloth gives only the qualitative warning.

---

## 5. vLLM support, structured outputs, multi-LoRA serving, throughput, quantization

### Takeaway
As of the vLLM dev docs dated 2026-12-06, **LoRA serving is supported** for Qwen3.5 (dense and MoE), Qwen3/Qwen3-Next, Gemma 4 (text and multimodal), Ministral 3, Granite, Nemotron-H, LFM2/LFM2-MoE, gpt-oss, Falcon-H1, EXAONE 4, Apertus, Sarvam and Muse. It is **not** listed as supported for **Gemma 4 12B Unified** or **Gemma 3n**; those would need merged weights. Structured outputs (XGrammar default) cost roughly 5–27% throughput on vLLM 0.23. No L4-specific benchmark for a 2026 small model was found.

### Cited Findings

**LoRA column in vLLM's supported-models list**

| Architecture | Covers | LoRA |
|---|---|---|
| `Qwen3_5ForConditionalGeneration` | Qwen3.5 dense | ✅ |
| `Qwen3_5MoeForConditionalGeneration` | Qwen3.5 MoE | ✅ |
| `Qwen3ForCausalLM`, `Qwen3MoeForCausalLM`, `Qwen3NextForCausalLM` | Qwen3 / Qwen3-Next | ✅ |
| `Gemma4ForCausalLM`, `Gemma4ForConditionalGeneration` | Gemma 4 text / multimodal | ✅ |
| `Gemma4UnifiedForConditionalGeneration` | Gemma 4 12B encoder-free | blank (not supported) |
| `Gemma3nForConditionalGeneration` | Gemma 3n | blank (not supported) |
| `GraniteForCausalLM`, `GraniteMoeHybridForCausalLM` | Granite | ✅ |
| `NemotronHForCausalLM` | Nemotron-H | ✅ |
| `Lfm2ForCausalLM`, `Lfm2MoeForCausalLM` | LFM2 / LFM2-MoE | ✅ |
| `GptOssForCausalLM` | gpt-oss | ✅ |
| `FalconH1ForCausalLM` | Falcon-H1 | ✅ |
| `Exaone4ForCausalLM` | EXAONE 4 | ✅ |
| `ApertusForCausalLM` | Apertus | ✅ |
| Mistral3 / Ministral-3 | Ministral 3 | ✅ |
| Sarvam | Sarvam | ✅ (Transformers backend) |
| `MuseGlimmer*` | Muse Glimmer | ✅ |

— [vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models.html)
- The same extraction marked Llama, Phi3, Olmo2/3 and SmolLM3 as "Transformers modeling backend only". This is surprising for Llama and may be an extraction error; verify directly. — [vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models.html)

**Version requirements**
- Qwen3.5 initially required vLLM main/nightly. — [HF: Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Unsloth noted vLLM 0.16.0 did not support Qwen3.5. — [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Nemotron 3 Nano 4B needs vLLM ≥0.15.1 and a custom `nano_v3` reasoning parser file. — [HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)

**Structured outputs**
- vLLM defaults to **XGrammar** for JSON schemas, with Outlines as fallback. The backend is set at engine startup; request-level selection was removed. — [vLLM forum](https://discuss.vllm.ai/t/general-questions-on-structured-output-backend/1444)
- With cached schemas, time per output token was only slightly higher than unconstrained generation. Unique-schema workloads are harder and sensitive to threading. — [Red Hat Developers](https://developers.redhat.com/articles/2025/06/03/structured-outputs-vllm-guiding-ai-responses)
- On vLLM 0.23, JSON constraints reduced throughput by a factor of 1.05–1.27, keeping 79–95% of unconstrained throughput. Older "2x slowdown" estimates are outdated; measure on your own stack. — [arXiv 2611.10845](https://arxiv.org/pdf/2611.10845)
- XGrammar reports near-zero TPOT overhead in MLC-LLM (a different engine). — [arXiv 2411.15100](https://arxiv.org/pdf/2411.15100)

**Throughput reference points** (Llama 3.1 8B; no 2026-model numbers found)

| GPU | Setup | Throughput | Source |
|---|---|---|---|
| H100 | FP8, vLLM 0.10.0, MLPerf v5.1 (avg 778 input / 73 output tokens) | 5,777 tok/s offline, 5,103 server | [Red Hat MLPerf v5.1](https://www.redhat.com/en/blog/efficient-and-reproducible-llm-inference-red-hat-mlperf-inference-v51-results) |
| L40S | same as above | 1,642 offline / 1,207 server | [Red Hat MLPerf v5.1](https://www.redhat.com/en/blog/efficient-and-reproducible-llm-inference-red-hat-mlperf-inference-v51-results) |
| RTX 4090 | single-user | FP16 ~340 tok/s, AWQ ~579, GPTQ ~599 | [ermolushka blog](https://ermolushka.github.io/posts/vllm-benchmark-4090) |

- The RTX 4090 degrades sharply under concurrency. — [ermolushka blog](https://ermolushka.github.io/posts/vllm-benchmark-4090)
- vLLM FP8 uses Hopper/Ada tensor-core FP8 units (H100, L40S). FP8 checkpoints load directly. — [Red Hat Developers: FP8 in vLLM](https://developers.redhat.com/articles/2024/07/15/vllm-brings-fp8-inference-open-source-community)
- Multi-adapter serving precedent: LoRA Land served 25 Mistral-7B LoRA adapters on a single A100 via LoRAX. — [arXiv 2405.00732](https://arxiv.org/html/2405.00732v1)

### Inferences
- **Serving recommendations:**
  - Pick a model whose vLLM class shows LoRA ✅. This allows one base plus several task adapters (sentence-simplify, idiom-explain, implicit-meaning, or per-language adapters) with `--enable-lora --max-loras N`.
  - **Avoid Gemma 4 12B Unified if multi-LoRA serving is planned**; merge adapters instead.
  - Gemma 4 E4B (`Gemma4ForConditionalGeneration`) does support LoRA.
- Qwen3.5 small models load as multimodal in vLLM. For a text-only service, cap image inputs to zero to save memory (e.g. `--limit-mm-per-prompt`). The exact flag behaviour is unverified.
- **Thinking and JSON together:** with a reasoning parser active, guided JSON should constrain only the final answer. Serving in non-thinking mode is simpler, avoids the reasoning-plus-grammar interaction, and is cheaper per sentence.
- **L4 (24 GB, Ada, FP8-capable):**
  - A 4B model in BF16 (~8 GB of weights) or a 9B model in FP8 (~9–10 GB) leaves ample KV-cache room.
  - Short per-sentence prompts favour high batch concurrency.
  - Expect throughput well below the L40S's ~1.2–1.6k tok/s for 8B. This is extrapolated, not measured.
- Hybrid linear-attention or Mamba models (Qwen3.5, Nemotron Nano, Granite 4.0-H, Falcon-H1) mainly gain on long context. For short per-sentence calls, the advantage over a plain dense transformer is small. Compatibility of FP8/AWQ quantization plus LoRA plus hybrid layers should be smoke-tested before committing.

### Gaps
- No published L4 or A10 throughput for Qwen3.5-4B/9B, Gemma 4 E4B or Granite 4.1 8B.
- No source on LoRA and guided-decoding interaction cost.
- No verified AWQ/GPTQ/FP8 checkpoint availability per 2026 model, nor whether vLLM LoRA works on top of FP8/AWQ for hybrid architectures.

---

## 6. Evidence that small distilled/fine-tuned models can match large ones on simplification/rewriting

### Takeaway
Strong general evidence shows task-specific fine-tunes or distillations of 7B-class (and even sub-1B) models beating GPT-4-class models on narrow tasks: LoRA Land, and Distilling Step-by-Step. Simplification-specific evidence is **mixed**. Task-trained Llama beat GPT-4 on health text simplification, and distillation boosts lexical-simplification metrics. But a 2026 study found small decoder models still lag LLMs on rewriting, with meaning loss and hallucination. A 2025 paper found distillation **increased harmful simplifications**. Fidelity, NeuriRead's core requirement, is exactly where small models are weakest, so a fidelity eval and fallback routing are mandatory.

### Cited Findings
- **LoRA Land (Predibase, 2024):** 310 LoRA fine-tunes of 10 base models across 31 tasks (4-bit adapters). On average they beat base models by 34 points and GPT-4 by 10 points; 224 of 310 beat GPT-4. Every fine-tuned 7B model except the gemma-7b variants beat GPT-4 on overall average. Note it is vendor-authored. — [arXiv 2405.00732](https://arxiv.org/abs/2405.00732); [HF comment calling it an ad](https://huggingface.co/papers/2405.00732)
- **Distilling Step-by-Step (Google, ACL Findings 2023):** a 770M T5 trained with LLM rationales surpassed 540B PaLM using 80% of the labeled data. Training needed 50–85% fewer examples. Results cover four NLU benchmarks, not generation. — [arXiv 2305.02301](https://arxiv.org/abs/2305.02301)
- **Health text simplification (digestive-cancer education):** Llama models with task-specific training outperformed GPT-4. GPT-4 edited the original more extensively, so its output diverged more from the source, which bears on fidelity. — [arXiv 2401.15043](https://arxiv.org/html/2401.15043)
- **Lexical simplification with small LLMs (INLG 2025):** Gemma 2 9B generated 30k synthetic pairs per language from Wikipedia. Knowledge distillation **raised automatic metrics but increased harmful simplifications**. Output probability is a useful signal for detecting harmful outputs. — [arXiv 2509.25086](https://arxiv.org/html/2509.25086); [ACL Anthology](https://aclanthology.org/2025.inlg-main.15.pdf)
- **Chinese lexical simplification (EMNLP 2024):** small models fine-tuned on generated data beat GPT-4 on targeted word types. Sub-1B models struggled more. — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.849.pdf)
- **Counter-evidence (arXiv 2601.03874, Jan 2026):** small decoder-only LMs on ASSET (simplification) and JFLEG (grammar) "remain below strong baselines and current LLMs" and "struggle with retaining meaning and with hallucinations". The author concludes current SLMs are "not yet competitive enough with modern LLMs for rewriting". — [arXiv 2601.03874](https://arxiv.org/abs/2601.03874)
- **CLEF 2025 SimpleText:** gpt-4.1-mini was best; fine-tuned models showed mixed results. — [arXiv 2512.16541](https://arxiv.org/html/2512.16541)
- **Readability vs meaning trade-off:**
  - A 2026 controllable-simplification paper describes a fundamental trade-off between simplification and meaning preservation, worse at lower readability targets. — [arXiv 2602.07499](https://www.arxiv.org/pdf/2602.07499)
  - A 2025 textbook-simplification study reported large complexity reductions while generally preserving meaning, with summarization and elaboration as edge cases. — [arXiv 2501.09158](https://arxiv.org/pdf/2501.09158)
  - Both were seen as search snippets only.

### Inferences
- Distillation into a 4–9B student is well supported for **narrow, schema-bound transformations**, which NeuriRead's per-sentence JSON tasks are. Open-ended full-text simplification is riskier.
- The two documented failure modes, meaning loss and "harmful" over-simplification, match NeuriRead's "no dropped concepts/key terms" constraint. Practical mitigations:
  - Include key-term lists in the input and require them in the JSON output (a schema field), with a post-check.
  - Use teacher-judged fidelity scoring on a held-out set.
  - Use logprob/confidence-based routing to the larger fallback model, as 2509.25086 suggests.
- Several studies are on 2023–2024 models (T5, Llama 2, Mistral 7B). 2026 bases (Qwen3.5, Gemma 4, Granite 4.1) start from much stronger instruction following, so the distillation ceiling should be higher. This has not been directly measured.

### Gaps
- No paper was found that distils a 2025–2026 frontier teacher into a 2025–2026 3–9B student specifically for educational or neurodivergent-accessible simplification with fidelity metrics.
- SARI numbers from 2601.03874 and the model sizes it tested were not extracted; the abstract page lacked them.
- No published case study was found of "Easy-to-Read"/plain-language production systems using a fine-tuned small model.

---

## 7. Recommendation tiers: ranked fitness as a fine-tuning base for NeuriRead

### Takeaway
- **Best 3–4B: Qwen3.5-4B.** Runners-up are Gemma 4 E4B and Granite 4.1 3B.
- **Best 7–9B: Qwen3.5-9B** on quality, and **Granite 4.1 8B** on simplicity and risk. Ministral 3 8B is a strong Apache alternative.
- **Best small MoE: Qwen3.6-35B-A3B or Gemma 4 26B-A4B.** Both are poor *student* choices for this per-sentence task because training needs 40–74 GB+ and serving memory is high. They fit better as the "larger model" tier.

### Cited Findings (basis for ranking; details and sources in sections 1–5)
- Qwen3.5-4B:
  - IFEval 89.8, IFBench 59.2, MMLU-Pro 79.1, MMMLU 76.1, 201 languages, Apache 2.0, base and instruct. — [HF](https://huggingface.co/Qwen/Qwen3.5-9B)
  - bf16 LoRA ~10 GB; QLoRA not recommended. — [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
  - vLLM LoRA ✅. — [vLLM](https://docs.vllm.ai/en/latest/models/supported_models.html)
- Gemma 4 E4B:
  - MMLU-Pro 69.4, MMMLU 76.6, Apache 2.0, 128K context, 8B params with embeddings (4.5B effective), no empty-thought-block quirk. — [Gemma 4 card](https://gemma.ai/models/gemma-4/model-card/)
  - QLoRA ~10 GB recommended by Unsloth. — [Unsloth](https://unsloth.ai/docs/models/gemma-4/train)
  - vLLM LoRA ✅. — [vLLM](https://docs.vllm.ai/en/latest/models/supported_models.html)
- Granite 4.1 3B / 8B:
  - Dense vanilla transformer, Apache 2.0, base models.
  - IFEval 82.30 / 87.06; Arena-Hard 37.8 / 68.98.
  - 12 languages with no Indic.
  - — [HF](https://huggingface.co/ibm-granite/granite-4.1-8b)
- Qwen3.5-9B:
  - IFEval 91.5, IFBench 64.5, MMLU-Pro 82.5, MMMLU 81.2. — [HF](https://huggingface.co/Qwen/Qwen3.5-9B)
  - bf16 LoRA ~22 GB. — [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Ministral 3 8B:
  - Arena-Hard 50.9, WildBench 66.8, Apache 2.0, base/instruct/reasoning. — [arXiv 2601.08584](https://arxiv.org/html/2601.08584v1)
- Small MoE:
  - Qwen3.5-35B-A3B bf16 LoRA ~74 GB. — [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
  - Gemma 4 26B-A4B LoRA >40 GB; MMLU-Pro 82.6; MMMLU 86.3. — [Unsloth](https://unsloth.ai/docs/models/gemma-4/train); [Gemma card](https://gemma.ai/models/gemma-4/model-card/)
  - gpt-oss-20b QLoRA ~14–16 GB but Harmony-format and reasoning-centric. — [Unsloth](https://docs.unsloth.ai/new/gpt-oss-how-to-run-and-fine-tune/tutorial-how-to-fine-tune-gpt-oss)

### Inferences

**Ranked list (fitness as a NeuriRead student base)**

| Rank | Model | Why | Caveat |
|---|---|---|---|
| 1 | **Qwen3.5-4B** (Apache 2.0) | Best instruction following and multilingual coverage at 4B; LoRA-servable in vLLM; trains on a single 16 GB GPU in bf16 LoRA; cheap to serve at high concurrency on L4/A10 | Hybrid DeltaNet architecture and multimodal wrapper add tooling friction; thinking must be disabled; Unsloth advises against QLoRA |
| 2 | **Qwen3.5-9B** (Apache 2.0) | Best overall small model; headroom for harder implicit-meaning / idiom explanations | 22 GB bf16 LoRA means a 24 GB+ GPU; roughly 2x serving cost of 4B |
| 3 | **Granite 4.1 8B** (Apache 2.0) | Plain dense transformer, so standard QLoRA, AWQ/FP8 and vLLM LoRA all "just work"; strong IFEval/Arena-Hard; enterprise provenance | Weaker knowledge (MMLU-Pro 56) and no Indian languages |
| 4 | **Gemma 4 E4B** (Apache 2.0) | Strong multilingual (140+ pretrain languages), Unsloth QLoRA 10 GB, LoRA-servable, no thinking-block quirk at E-sizes | PLE makes it 8B in memory; no IFEval published |
| 5 | **Ministral 3 8B / 3B** (Apache 2.0) | Good writing-quality proxies (WildBench/Arena-Hard), base checkpoints available, standard architecture | Less multilingual detail; no IFEval published |
| 6 | **Granite 4.1 3B** | Lowest-risk 3B for English-only | — |
| 7 | **Olmo 3 7B** | Fully open data, which suits auditability and research claims | Behind on knowledge and AlpacaEval; "research and educational use" guideline language |
| 8 | **Nemotron 3 Nano 4B** | — | English-only, NVIDIA license, no base model, reasoning-first |
| 9 | **Phi-4-mini** | MIT | Feb 2025 vintage; weaker multilingual (49.3 MMLU-multi) |
| 10 | **Llama 3.2 3B / 3.1 8B** | Mature ecosystem, Hindi support | Superseded on quality; Llama license naming/attribution clauses |

- **Exclude or deprioritize:**
  - EXAONE: non-commercial or unclear license.
  - DeepSeek-R1 distills: reasoning-specialized, old, and verbose (not re-verified).
  - LFM2.5: license terms and limited capability at 1.2B; the 8B-A1B is an interesting edge option but niche.
  - Sarvam-30B: Indic strength, but immature tooling and MoE size.
  - Qwen4-35B-A3B: released 2–3 days ago with a novel architecture.
- **Small MoE tier (best → worst for this use):**
  1. Qwen3.6-35B-A3B. It is the newest stable Qwen MoE, Apache 2.0 and vLLM-LoRA-capable through the Qwen3.5-MoE class (inferred from the shared architecture). It needs ~74 GB to bf16-LoRA.
  2. Gemma 4 26B-A4B: higher MMLU-Pro/MMMLU than any dense small model, Apache 2.0, LoRA >40 GB.
  3. Nemotron 3 Nano 30B-A3.5B.
  4. gpt-oss-20b. It is cheapest to fine-tune (QLoRA ~14–16 GB), but Harmony formatting and its reasoning orientation are a poor fit for terse per-sentence JSON.

  MoE active parameters (3–4B) give 4B-like per-token compute. All 25–35B weights must still sit in GPU memory: about 50–70 GB in BF16, 25–35 GB in FP8 (computed from parameter counts). That undercuts the "low cost" goal versus a dense 4B, so MoE is better reserved for the larger "glossary/section + fallback" tier.
- **Suggested path:**
  1. Run a bake-off by LoRA-fine-tuning Qwen3.5-4B, Granite 4.1 8B (or 3B) and Gemma 4 E4B on the same distilled set.
  2. Evaluate on a NeuriRead fidelity eval (key-term retention, concept coverage, JSON validity under vLLM guided decoding, readability delta).
  3. Escalate to Qwen3.5-9B only if 4B fidelity falls short.

### Gaps
- No head-to-head fine-tuned results exist for these 2026 small models on simplification or rewriting. The ranking rests on vendor benchmarks plus tooling and license fit, and must be validated empirically.
- Vendor benchmark modes (thinking vs non-thinking) are inconsistent across model cards, so cross-vendor IFEval comparisons are approximate.
- No Artificial Analysis small-model index numbers were retrieved in this session.
