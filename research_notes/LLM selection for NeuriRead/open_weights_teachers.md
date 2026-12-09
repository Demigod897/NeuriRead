# Large open-weights LLMs as distillation TEACHERS for NeuriRead (as of 6 Dec 2026)

Scope: open-weights models of roughly 30B+ parameters (dense or MoE), judged as teachers that will produce strict-JSON language-adaptation data (idiom/metaphor explanation, making implicit meaning explicit, study aids, sentence simplification with every concept and key term kept). The data will be used to QLoRA fine-tune a 3–8B student. Teacher requirements: the license allows commercial use and allows outputs to train another model; strong instruction following, writing and faithfulness; cheap bulk generation.

Source-quality warning for the report writer: most late-2026 release coverage comes from secondary aggregators and blogs (rits.shanghai.nyu.edu digests, fourweekmba, digitalapplied, letsdatascience, tech-insider, benchlm, artificialwatch). These often disagree on parameter counts, prices and license names. I read the primary LICENSE or model-card text only for Kimi K3.1 Pro, Qwen3.8-2.4T-A95B, Llama 4, Qwen3.5-397B-A17B, the DeepSeek V4.1-Flash news post and the vLLM recipe. Every other license summary is secondhand and is flagged where it matters.

---

## 1. Which large open-weights models are current as of Dec 2026 (names, dates, sizes, superseded status)?

### Takeaway
The open-weights frontier in Dec 2026 is almost entirely 0.5–2.8T-parameter MoE models, most of them Chinese. The models current at the top are:
- Kimi K3.1 Pro (Moonshot, weights 4 Nov 2026)
- Tencent Hy4 (4 Nov 2026)
- Amazon Ergo (1 Dec 2026)
- DeepSeek V4.1-Flash and its 1017 update (Sep/Oct 2026)
- GLM-5.3 (Aug 2026)
- MiMo-V2.6-Pro (Sep 2026)
- MiniMax M3 / M3.1 Flash (Jun/Oct 2026)
- Qwen3.8-2.4T-A95B (Aug 2026)
- Mistral Large 4 (Oct 2026)
- Meta Muse Spark Open (Oct 2026)
- Nemotron 3 Ultra (Jun 2026)
- Thinking Machines Inkling (Jul 2026)
- Reflection Beam (Oct 2026)
- StepFun Step 5 Preview (Oct 2026)

Llama 4, DeepSeek V3.x/R1/V4-Pro, Kimi K2.x, GLM-4.5–5.2, MiniMax M2.x and Qwen3 are superseded. Several announced successors (MiniMax M4, GLM 5.4, Step 5 final, Qwen4-Max, DeepSeek V4.1-Pro) have no downloadable weights as of 6 Dec 2026.

### Cited Findings

**Overall leaderboard snapshots (Dec 2026)**
- ArtificialWatch open-weights table (composed 5 Dec 2026; HF repos checked 6–8 Nov 2026) ranks the open models as follows:
  1. Kimi K3.1 Pro (2.8T, custom license, $2/$10)
  2. Hy4 (780B, listed "Apache 2.0", $0.834/$2.501)
  3. DeepSeek V4.1 Flash (763B by HF count, MIT)
  4. GLM-5.3 (753B, custom) and MiMo-V2.6 Pro (1.02T, MIT), tied
  6. Kimi K3
  7. MiniMax M3.1 Flash (220B, custom minimax-community)
  8. Step 5 Preview (604B, custom)
  9. DeepSeek V4 Pro (1.65T, MIT)
  10. GLM-5.3 Flash (321B, MIT)
  11. Mistral Large 4 (1.05T, custom)
  12. Muse Spark Open (822B, custom)
  13. GLM-5.2 (753B, MIT)
  14. Beam (501B, Apache 2.0)
  15. Inkling (952B, Apache 2.0)
  16. Inkling Small (266B, Apache 2.0) and MiniMax M3 (427B, custom), tied

  — [ArtificialWatch](https://artificialwatch.com/open-weights)
- AgentsPulse (updated 6 Dec 2026): Kimi K3.1 Pro (weights 4 Nov 2026, 2.8T/104B) leads the AA Progress Index at 337.33. It is followed by Tencent Hy4 (325.75), Amazon Ergo (1 Dec 2026, 1.1T/55B, 323.43), DeepSeek V4.1 Flash 1017 (17 Oct 2026, 321.20), GLM-5.3 (18 Aug 2026, 319.91), Kimi K3 (319.82) and MiniMax M3.1 Flash (23 Oct 2026, 316.57). Gemma 4 31B scores 252.70, gpt-oss-120b 239.76 and Llama 3.1 405B 164.03. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)
- AgentsPulse lists MiniMax M4 (announced 3 Dec), GLM 5.4 and Step 5 as "announced, not downloadable as of Dec 6". It lists Qwen4 Max as closed/API-only. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)
- Kimi K3.1 Pro has the highest Artificial Analysis Intelligence Index among open-weights models (47). — [Artificial Analysis leaderboard via search summary](https://artificialanalysis.ai/leaderboards/models)
- AA lag figures (3 Dec 2026): Kimi K3.1 Pro trails the closed frontier by 93 days and Amazon Ergo by 177 days. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)

**DeepSeek**
- **V4 (preview, 24 Apr 2026, MIT).** V4-Pro is 1.6T total / 49B active. V4-Flash is 284B / 13B. Both have 1M context. V4-Pro API price was $1.74 in (cache miss) / $3.48 out per M tokens. — [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/deepseek-releases-v4-open-source-1-6t-moe-with-1m-context), [TNW](https://thenextweb.com/news/deepseek-v4-pro-flash-launch-open-source)
- **V4.1-Flash (10 Sep 2026).** A "552B-parameter MoE" with "8B active parameters for input, 16B for output" and a new causal encoder–decoder architecture. Its KV cache needs 1/4 the HBM and 1/8 the SSD of the previous generation. V4-Pro API traffic was rerouted to V4.1-Flash from 14 Sep 2026 "until V4.1-Pro launches" (no date given). — [DeepSeek news](https://api-docs.deepseek.com/news/news260910)
- V4.1-Flash weights are on Hugging Face under MIT. — [TNW](https://thenextweb.com/news/deepseek-v4-1-flash-launch-v4-pro-retired-price-cut), [SiliconANGLE](https://siliconangle.com/deepseek-releases-v4-1-flash-says-it-outperforms-flagship-v4-pro)
- The vLLM recipe gives "552B backbone parameters plus 196B of Engram memory". Context is 1,048,576 tokens via YaRN x16 over a 65,536-token training window. — [vLLM recipes](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)
- **V4.1-Flash-1017 (17 Oct 2026).** A dated refresh with better reasoning, coding and agents and shorter outputs. Weights under MIT. — [TechNode](https://technode.com/2026/10/19/deepseek-releases-v4-1-flash-1017-with-stronger-coding-and-agent-capabilities/)
- **Superseded:** DeepSeek V3/V3.x/R1, V4-Pro (retired from the API) and V4-Flash 0731. DeepSeek-R1 scores 209.00 on the AA Progress Index versus 321.20 for V4.1 Flash 1017. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)

**Qwen (Alibaba)**
- **Qwen3.5 (Feb 2026, Apache 2.0).** The flagship open model is Qwen3.5-397B-A17B: 397B total / 17B active, 262,144 native context (1.01M with YaRN), 201 languages and dialects. — [HF model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- Qwen3.5-27B, -35B-A3B and -122B-A10B were added on 24 Feb 2026. — [Alibaba Cloud blog / search summary](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894), [VentureBeat](https://venturebeat.com/technology/alibabas-new-open-source-qwen3-5-medium-models-offer-sonnet-4-5-performance)
- **Qwen3.8-2.4T-A95B (weights 13 Aug 2026).** 2.4T total / 95B active, 262K native context (about 1.01M extended). The open checkpoint is text-only. It ships under a custom license, not Apache. — [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/qwen3-8-2-4t-a95b-alibaba-open-weights-its-max-tier-flagship/)
- **Qwen3.8-27B** is Apache 2.0. — [eWeek](https://www.eweek.com/news/alibaba-qwen3-8-27b-license-apac-china/)
- **Qwen4-35B-A3B (Apache 2.0, 4 Dec 2026)** is the first open Qwen4 model. Qwen4-Max has no weights. — [LetsDataScience](https://letsdatascience.com/news/alibaba-qwen-releases-open-weight-qwen4-35b-a3b-under-apache-dfa38350), [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)
- **Superseded:** Qwen3-235B-A22B(-2507) and Qwen3-Coder-480B.

**Moonshot Kimi**
- **K2.5** (Jan 2026, "modified MIT") — [Simon Willison](https://simonwillison.net/2026/Jan/27/kimi-k25)
- **K2.6** (Apr 2026, 1T / 32B, 256K) — [Artificial Analysis](https://www.artificialanalysis.ai/articles/recent-open-weights-model-launches)
- **K3** (weights 27 Jul 2026, 2.8T, bespoke "Kimi K3 License") — [Simon Willison](https://simonwillison.net/2026/Jul/27/kimi-k3/), [VentureBeat](https://venturebeat.com/technology/kimi-k3s-full-weights-are-here-but-theyre-open-with-a-caveat-what-enterprises-should-know)
- **K3.1 Pro** (launched 23 Oct 2026, weights 4 Nov 2026, ungated). 2.8T total / 104B active, 1,048,576 context, MXFP4 weights with MXFP8 activations (QAT). About 1.56 TB of files. — [TechNode](https://technode.com/2026/11/05/moonshot-ai-releases-kimi-k3-1-pro-model-weights/), [HF model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), [braindetox](https://braindetox.kr/en/posts/kimi_k3_1_pro_weights_released.html)
- **Superseded:** K2, K2 Thinking, K2.5, K2.6 and K3.

**Zhipu / Z.ai GLM**
- **GLM-5** (11 Feb 2026, 744B MoE, MIT, text-only) — [HF blog](https://huggingface.co/blog/mlabonne/glm-5), [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/glm-5-zhipu-ai-ships-a-744b-open-weight-frontier-model/)
- **GLM-5.2** (753B, MIT) — [VentureBeat](https://venturebeat.com/technology/z-ais-open-weights-glm-5-2-beats-gpt-5-5-on-multiple-long-horizon-coding-benchmarks-for-1-6th-the-cost)
- **GLM-5.3** (announced 14 Aug, weights 28 Aug 2026; 753B MoE; 1M context, 128K max output; bespoke "GLM-5.3 License") — [Digital Applied](https://www.digitalapplied.com/blog/glm-5-3-weights-bespoke-license-not-mit)
- **GLM-5.3-Flash** (26 Aug 2026; 320B / 18B; plain MIT) — [Digital Applied](https://www.digitalapplied.com/blog/glm-5-3-weights-bespoke-license-not-mit)
- **Superseded:** GLM-4.5, 4.6, 5 and 5.2. GLM 5.4 has been announced but is not downloadable. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)

**MiniMax**
- **M2.5** (12 Feb 2026, 230B / 10B, modified MIT with commercial attribution). AA marks it deprecated in favour of **M2.7** (18 Mar 2026). — [Artificial Analysis](https://artificialanalysis.ai/models/minimax-m2-5), [MiniMax](https://www.minimax.io/blog/minimax-m25)
- **M3** (API 1 Jun, HF about 7 Jun 2026). About 428B total / 23B active, native multimodal, 1M context. HF license tag is `other` / "minimax-community". — [HF README](https://huggingface.co/MiniMaxAI/MiniMax-M3/raw/main/README.md), [NVIDIA NIM](https://docs.api.nvidia.com/nim/reference/minimaxai-minimax-m3)
- **M3.1 Flash** (weights 23 Oct 2026, same 428B / 23B spec per TechNode; ArtificialWatch lists 220B, which conflicts). — [TechNode](https://technode.com/2026/10/23/minimax-releases-open-weights-for-428-billion-parameter-m3-1-flash-model/), [ArtificialWatch](https://artificialwatch.com/open-weights)
- **M4** announced 3 Dec 2026, no weights yet. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)

**Meta**
- **Llama 4.** Scout and Maverick are under the Llama 4 Community License. Behemoth was never publicly released and was reportedly used only as an internal codistillation teacher. Meta's hosted Llama API reportedly shut down on 6 Jul 2026. — [secondary summary, dev.to](https://dev.to/docdavkitty/meta-abandons-llama-for-muse-spark-the-end-of-open-source-ais-biggest-champion-5fdh), [TechCrunch 2025](https://techcrunch.com/2025/04/05/meta-releases-llama-4-a-new-crop-of-flagship-ai-models)
- **Muse Spark Open** (15 Oct 2026, Meta Superintelligence Labs). 816B MoE (HF metadata says 822B), about 42B active, 1M context. Text, image, video and audio in; text out. Muse Model License. — [Digital Applied](https://www.digitalapplied.com/blog/meta-muse-spark-open-open-weights-licence-hardware)
- **Muse Glimmer** (30B, reportedly Apache 2.0, distilled from Muse Spark). This is a student-size model, not a teacher. — [The New Stack](https://thenewstack.io/meta-glimmer-distillation-enterprise/)

**Mistral Large 4**
- Preview 6 Oct, weights 29 Oct 2026. HF repo `mistralai/Mistral-Large-4-1T-A52B`. About 1T total, 49B active (52B including embeddings and output layers), 128 experts (4 active + 1 shared), 1M context. Text and image in. Low/medium/high reasoning settings. Mistral Ecosystem Open-Weight License. — [LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)

**OpenAI**
- **gpt-oss-120b** (5 Aug 2025, Apache 2.0, open-weight reasoning model, runs on a single 80 GB GPU). No successor found in 2026 searches. — [OpenAI](https://openai.com/index/introducing-gpt-oss/)

**Google**
- **Gemma 4** (Apache 2.0). Sizes are E2B, E4B, 26B MoE and 31B Dense. The 31B is the largest; Google claimed it was the #3 open model on Arena text at launch, and its BF16 weights fit one 80 GB H100. — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)

**NVIDIA**
- **Nemotron 3 Ultra 550B-A55B** (released 4 Jun 2026). Hybrid LatentMoE (Mamba-2 + MoE + attention, with MTP). BF16 and NVFP4 checkpoints. OpenMDW License v1.1. — [NVIDIA model card](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/modelcard), [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-nemotron-3-ultra-powers-faster-more-efficient-reasoning-for-long-running-agents/)
- **Nemotron 3 Super 120B-A12B** is listed on OpenRouter. — [BenchLM OpenRouter snapshot](https://benchlm.ai/hosts/openrouter)
- **Nemotron 3.5 Super VL** was at one point "the leading US open weight model" at AA Intelligence Index 26. — [search summary of Artificial Analysis](https://www.artificialanalysis.ai/articles/recent-open-weights-model-launches)

**Amazon Ergo**
- 1 Dec 2026. 1.1T total / 55B active (256 routed experts, 8 active, plus 1 shared). 1,048,576 input context, 131,072 max output. Text-only. "Always reasons". Focused on coding and agents. Amazon Ergo Open-Weights License. — [Digital Applied](https://www.digitalapplied.com/blog/amazon-ergo-open-weights-price-licence), [PPC Land](https://ppc.land/amazon-makes-its-1-1-trillion-parameter-ergo-model-free-to-download/)

**Tencent Hunyuan (Hy4)**
- **Hy4 Preview** (28 Aug 2026, 770B / 49B, Apache 2.0) — [HF](https://huggingface.co/tencent/Hy4-Preview), [TechNode](https://technode.com/2026/08/28/tencent-open-sources-hy4-preview-with-770b-parameters-and-a-1m-token-context/)
- **Hy4 full** (4 Nov 2026, 770B / 49B, 1,048,576 context; text, image and video understanding plus computer use; Tencent Hy License 1.0) — [ibl.ai](https://ibl.ai/blog/tencent-hy4-full-release-licence-maas-terms.md)
- **Hy4 flash** weights also released, Nov 2026. — [TechNode](https://technode.com/2026/11/19/tencent-releases-hy4-flash-model-weights-for-local-deployment/)

**Xiaomi MiMo**
- **MiMo-V2.6-Pro** (about 21–22 Sep 2026, MIT, 1.02T / 42B, 1M context) and **MiMo-V2.6-Flash** (310B / 15B). Also released: an RL stack and a 9B distilled student, MiMo-V2.6-Distill-Qwen-9B. — [PC Watch](https://pc.watch.impress.co.jp/docs/news/2142608.html), [eWeek](https://www.eweek.com/news/xiaomi-mimo-v26-open-source-rl-reproduction/)
- V2.6-Pro scored 46 on the AA Intelligence Index at release, first among open-weights models. — [The Batch](https://www.deeplearning.ai/the-batch/an-unexpected-open-weights-leader)
- **Superseded:** MiMo V2.5 Pro (1T / 42B, Apr 2026). — [Artificial Analysis](https://www.artificialanalysis.ai/articles/recent-open-weights-model-launches)

**Meituan LongCat**
- **LongCat-2.0** (announced 30 Jun, weights about 5–6 Jul 2026; 1.6T MoE; 1M context; MIT; coding-focused; trained on Chinese chips) — [OpenSourceForU](https://www.opensourceforu.com/2026/06/meituan-open-sources-longcat-2-0-under-mit-license/), [Caixin](https://caixinglobal.com/2026-07-07/meituan-open-sources-16-trillion-parameter-ai-model-built-on-chinese-chips-102461495.html)
- **LongCat-2.5** (weights 9 Nov 2026, MIT, multimodal, about 48B active) — [LetsDataScience](https://letsdatascience.com/news/meituan-releases-longcat-25-vision-model-weights-under-mit-l-7ce8142e)

**Ant Group**
- **Ling-2.5-1T** (general model) and **Ring-2.5-1T** (reasoning), released mid-Feb 2026. Ling has 1T total / 63B active, 1M context via YaRN, and an open license on HF/ModelScope (exact license not verified). — [BusinessWire](https://www.businesswire.com/news/home/20260215551663/en/)
- OpenRouter lists Ling 3.0, 3.1 and 3.2 "Flash" models, but I found no Ling 3 flagship weights. — [BenchLM OpenRouter snapshot](https://benchlm.ai/hosts/openrouter)

**StepFun**
- **Step 5 Preview** (weights 15 Oct 2026, about 600B / 27B, 1M context, BF16 and FP8, "StepFun Model License 1.0"). — [MarkTechPost](https://www.marktechpost.com/2026/10/16/stepfun-releases-step-5-preview-open-weights-600b-moe-27b-active-1m-context/)

**Baidu**
- **ERNIE 5.5 Flash Preview** (late Nov 2026, 280B / 14B, 1M context, still in training). The license is disputed: reported as Apache 2.0 by some, and as a custom license with a $50M revenue gate by others. — [TechNode](https://technode.com/2026/11/25/baidu-opens-ernie-5-5-flash-preview-weights-with-million-token-context/), [FourWeekMBA](https://fourweekmba.com/ai-baidu-opens-ernie-5-5-flash-weights-free-up-to-50m-revenue/)
- ERNIE 5.0 is proprietary. — [VentureBeat](https://venturebeat.com/ai/baidu-unveils-proprietary-ernie-5-beating-gpt-5-performance-on-charts)

**Cohere**
- **Command A+** (20 May 2026, Apache 2.0, 218B / 25B, 128K input, AA index 37). This is Cohere's first fully Apache-licensed model. — [Cohere blog / search summary](https://cohere.com/blog/command-a-plus), [VentureBeat](https://venturebeat.com/ai/cohere-cracks-lossless-quantization-and-native-citations-with-first-full-apache-2-0-licensed-open-model-command-a/)
- The original Command A and Command A Reasoning are CC-BY-NC 4.0, so non-commercial only. — same sources

**Thinking Machines**
- **Inkling** (15 Jul 2026, 975B / 41B, Apache 2.0, multimodal, 1M context, trained on 45T tokens) — [gHacks](https://www.ghacks.net/2026/07/16/thinking-machines-lab-releases-inkling-a-975-billion-parameter-open-weights-ai-model-under-apache-2-0/), [Simon Willison](https://simonwillison.net/2026/Jul/16/inkling)
- **Inkling Small** (about 266–276B / 12B, Apache 2.0) — [ArtificialWatch](https://artificialwatch.com/open-weights)
- **Inkling 2 Small** (12 Nov 2026) — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)

**Reflection AI**
- **Beam** (weights 16 Oct 2026, 501B / about 23B, Apache 2.0, BF16/FP8/NVFP4 plus a drafter model). — [TNW](https://thenextweb.com/news/reflection-ai-beam-open-weight-model), [AI Weekly](https://aiweekly.co/alerts/reflection-ai-open-weights-beam-a-501b-apache-20-model-hitting-80-on-terminal)

**Other families checked (none has a large current model)**
- **IBM:** no Granite 5. The largest current model is Granite 4.2 at 30B (Apache 2.0). — [IBM Research](https://research.ibm.com/blog/introducing-granite-4-2), [The Decoder](https://the-decoder.com/ibm-drops-open-weight-granite-4-2-family-with-built-in-agentic-capabilities-under-apache-2-0/)
- **AI2:** no OLMo 4 found. The largest is Olmo 3 / 3.1 32B (Apache 2.0). — [arXiv 2512.13961](https://arxiv.org/abs/2512.13961), [AI2](https://allenai.org/olmo)
- **Microsoft:** no public large open-weight LLM in 2026. MAI-Base-2 (Oct 2026, about 2T) weights are licensed only to "trusted partners" via Azure. MAI-DS-R1 (2025, MIT, a DeepSeek-R1 derivative) is legacy. — [SiliconANGLE](https://siliconangle.com/2026/10/16/microsoft-reveals-cutting-edge-mai-base-2-model-with-2t-parameters/), [Constellation Research](https://www.constellationr.com/insights/news/microsofts-releases-mai-base-2-aimed-open-models-twist)

**Indian-language specialist**
- **Sarvam-105B** (Feb 2026, Apache 2.0, MoE with about 10.3B active). An upgraded checkpoint, Sarvam-105B-1711, followed on 22 Nov 2026 with improved instruction following and Indian languages. It covers the 10 most-spoken Indian languages plus English, with a tokenizer for all 22 scheduled languages. — [HF](https://huggingface.co/sarvamai/sarvam-105b), [Sarvam blog](https://www.sarvam.ai/blogs/sarvam-105b-1711/), [Sarvam docs](https://docs.sarvam.ai/api/models/sarvam-105b)

### Inferences
- The DeepSeek V4.1-Flash size discrepancy (552B from DeepSeek vs 763B from ArtificialWatch's HF count) is probably explained by the 196B "Engram memory" that sits outside the 552B backbone (552 + 196 = 748B, plus embeddings). Cite 552B backbone + 196B Engram.
- Superseded or not recommended as teachers: Llama 4 Scout/Maverick (old, Meta has moved to Muse), DeepSeek V3.x/R1/V4-Pro, Kimi K2.x, GLM-4.5/4.6/5, MiniMax M2.x, Qwen3-235B, Command A (non-commercial), Granite/OLMo (too small to be strong teachers).
- Several "announced" models (MiniMax M4, GLM 5.4, Step 5 final, DeepSeek V4.1-Pro) may ship soon. The Stage 3 plan should pick a teacher at run time and re-check, because the leader changes roughly every 1–2 months.

### Gaps
- Exact release dates for Gemma 4, Nemotron 3 Super and Hy4 flash were not confirmed from primary sources.
- MiniMax M3.1 Flash size is unresolved (428B per TechNode vs 220B per ArtificialWatch).
- Exact Ling-2.5-1T license text not verified.
- Whether a "Qwen3.6/3.7" large open model exists between 3.5 and 3.8 was not checked.

---

## 2. Licenses: commercial use, using outputs to train other models, naming/attribution, regional restrictions

### Takeaway
The cleanest teacher licenses are:
- MIT: DeepSeek V4/V4.1-Flash, MiMo-V2.6, GLM-5.2, GLM-5.3-Flash, LongCat
- Apache 2.0: Qwen3.5, Inkling, Beam, Command A+, Gemma 4, gpt-oss, Sarvam, Hy4-Preview
- OpenMDW-1.1: Nemotron 3

All of these allow commercial use and do not restrict training on outputs. The new 2026 wave of "MIT-like" custom licenses (Kimi K3/K3.1, GLM-5.3, Qwen3.8-2.4T, Hy4, Mistral Large 4, MiniMax M3, Amazon Ergo, Muse) mostly gate only large model-as-a-service hosts. These gates do not bite on an internal data-generation run for an edtech startup.

The two licenses that do bite are Muse Spark Open and Llama 4:
- **Muse Spark Open:** a model distilled from its outputs becomes a "Derivative". It must carry "Built with Muse Spark Open" and inherits an AUP stating the model is not intended for under-18s. That is a serious problem for a student-facing product.
- **Llama 4:** any distributed model trained on Llama outputs must have a name beginning with "Llama".

### Cited Findings

**Permissive (MIT / Apache 2.0 / OpenMDW)**
- **DeepSeek V4 and V4.1-Flash (including 1017):** MIT. — [TNW](https://thenextweb.com/news/deepseek-v4-1-flash-launch-v4-pro-retired-price-cut), [TechNode](https://technode.com/2026/10/19/deepseek-releases-v4-1-flash-1017-with-stronger-coding-and-agent-capabilities/)
- **Qwen3.5-397B-A17B:** Apache-2.0. — [HF](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- **MiMo-V2.6 Pro/Flash:** MIT on the HF repos. — [eWeek](https://www.eweek.com/news/xiaomi-mimo-v26-open-source-rl-reproduction/)
- **GLM-5.3-Flash:** plain unmodified MIT. **GLM-5.2:** MIT. — [Digital Applied](https://www.digitalapplied.com/blog/glm-5-3-weights-bespoke-license-not-mit), [VentureBeat](https://venturebeat.com/technology/z-ais-open-weights-glm-5-2-beats-gpt-5-5-on-multiple-long-horizon-coding-benchmarks-for-1-6th-the-cost)
- **Inkling:** Apache 2.0, "no restrictions". **Beam:** Apache 2.0. — [gHacks](https://www.ghacks.net/2026/07/16/thinking-machines-lab-releases-inkling-a-975-billion-parameter-open-weights-ai-model-under-apache-2-0/), [TNW](https://thenextweb.com/news/reflection-ai-beam-open-weight-model)
- **Gemma 4:** Apache 2.0 (a change from the earlier Gemma Terms). — [Google](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- **gpt-oss-120b:** Apache 2.0. — [OpenAI](https://openai.com/index/introducing-gpt-oss/)
- **Command A+:** Apache 2.0. The original Command A and Command A Reasoning are CC-BY-NC, which rules them out commercially. — [VentureBeat](https://venturebeat.com/ai/cohere-cracks-lossless-quantization-and-native-citations-with-first-full-apache-2-0-licensed-open-model-command-a/)
- **Nemotron 3 Ultra:** OpenMDW License Agreement v1.1, described by NVIDIA as "the Linux Foundation's permissive license purpose-built for open AI model distributions". One Dell HF mirror header says "NVIDIA Open Model License" instead, which conflicts. — [NVIDIA](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/modelcard), [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-nemotron-3-ultra-powers-faster-more-efficient-reasoning-for-long-running-agents/)
- **LongCat-2.0 / 2.5:** MIT. — [OpenSourceForU](https://www.opensourceforu.com/2026/06/meituan-open-sources-longcat-2-0-under-mit-license/), [LetsDataScience](https://letsdatascience.com/news/meituan-releases-longcat-25-vision-model-weights-under-mit-l-7ce8142e)
- **Sarvam-105B:** Apache 2.0. — [HF](https://huggingface.co/sarvamai/sarvam-105b)
- **Hy4-Preview** (Aug 2026): Apache 2.0. — [HF](https://huggingface.co/tencent/Hy4-Preview)

**Custom "MIT-like" licenses with model-as-a-service (MaaS) gates**
- **Kimi K3.1 Pro License (primary text read)**
  - Grants the right to "run, deploy, fine-tune, or otherwise modify the Software and create derivative works".
  - Section 2: MaaS operators with more than $20M revenue in any 12 months need a separate agreement.
  - Section 3: products with more than 100M MAU or more than $20M monthly revenue must display "Kimi K3.1-Pro" prominently.
  - Section 4 exempts "internal use", meaning use that does not make the software, its outputs or its capabilities available to third parties.
  - There is no clause restricting use of outputs to train other models, no general naming rule for derivatives and no regional restriction.
  - — [HF LICENSE](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE)
- **Kimi K3 License:** bespoke and no longer called "modified MIT". It requires a separate agreement for large MaaS businesses; VentureBeat's summary says companies making more than $20M/yr need a commercial deal. — [Simon Willison](https://simonwillison.net/2026/Jul/27/kimi-k3/), [VentureBeat](https://venturebeat.com/technology/kimi-k3s-full-weights-are-here-but-theyre-open-with-a-caveat-what-enterprises-should-know)
- **Kimi K2.5 / MiniMax M2.5:** "modified MIT" with an attribution requirement for large commercial users. — [Simon Willison](https://simonwillison.net/2026/Jan/27/kimi-k25), [MiniMax](https://www.minimax.io/blog/minimax-m25)
- **GLM-5.3 License**
  - Grants rights "without restriction".
  - The only substantive addition: MaaS operators with more than $10B revenue over 12 months "must pass Z.AI's security review".
  - Keeps the MIT-style notice requirement, has no naming or display rule, and is silent on output ownership and on training other models.
  - — [Digital Applied](https://www.digitalapplied.com/blog/glm-5-3-weights-bespoke-license-not-mit), [The New Stack](https://thenewstack.io/zai-glm-weights-license/)
- **Qwen3.8-2.4T-A95B License (primary text read)**
  - Clause 1: products with more than 100M MAU or more than $20M monthly revenue must display the model name prominently.
  - Clause 2: MaaS or "AI Work Assistant" businesses with more than $50M revenue in 12 months need a separate license, with an internal-use exemption.
  - No "Built with Qwen" requirement, no clause on training other models with outputs, no regional restrictions.
  - — [HF LICENSE](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE)
- **Tencent Hy License 1.0 (Hy4 full)**
  - Apache-derived; its preamble says it "is not the Apache License, Version 2.0".
  - Section 10: MaaS operators with worldwide revenue above $50M, or a product with more than 100M MAU, need a separate license. Internal use is exempt.
  - The secondary source does not mention EU/UK/South Korea territorial exclusions (older Hunyuan licenses had these; unverified here).
  - — [ibl.ai](https://ibl.ai/blog/tencent-hy4-full-release-licence-maas-terms.md)
- **Mistral Ecosystem Open-Weight License** (Large 4)
  - A "modified version of the MIT license".
  - Any MaaS business needs a separate commercial license, with no revenue threshold.
  - Embedded end-user features and internal use are exempt.
  - Training on outputs was not addressed in the source.
  - — [LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)
- **MiniMax M3 "minimax-community"** license: HF tag `other`. Reportedly, commercial use above $20M annual revenue needs prior written authorization. One llm-stats page claiming MIT conflicts with this. — [search summary incl. HF README](https://huggingface.co/MiniMaxAI/MiniMax-M3/raw/main/README.md), [FourWeekMBA](https://fourweekmba.com/ai-minimax-opens-m3-1-flash-20m-products-need-its-sign-off/)
- **Amazon Ergo Open-Weights License**
  - Free commercial use, modification, fine-tuning and redistribution.
  - Clause 3: MaaS businesses with more than $20M revenue need a separate agreement.
  - Clause 4: bars using Ergo to reverse-engineer its training data.
  - The AUP says Ergo is "not intended for under-18s" and not validated for EU AI Act Article 6 high-risk uses.
  - Training other models on outputs is not addressed in the source.
  - — [Digital Applied](https://www.digitalapplied.com/blog/amazon-ergo-open-weights-price-licence)
- **StepFun Model License 1.0** (Step 5 Preview): Apache-style, but device makers (phones, vehicles, wearables and so on) and organizations above a revenue threshold need separate licenses. The license's provenance was disputed before release. — [Forkast](https://forkast.news/stepfuns-license-has-three-conditions-that-gate-deployment-open-weights-just-got-a-fine-print-problem/), [Forkast](https://forkast.news/step-5-ships-in-four-days-and-its-license-is-still-missing/)
- **ERNIE 5.5 Flash** license is unresolved (Apache 2.0 vs a custom license with a $50M gate). — [FourWeekMBA](https://fourweekmba.com/ai-baidu-opens-ernie-5-5-flash-weights-free-up-to-50m-revenue/)

**Licenses that restrict distillation students**
- **Muse Model License (Muse Spark Open)**
  - A "Derivative" includes any model "created, trained, modified (including fine-tuned), distilled, or otherwise improved" using the software "or any outputs or results thereof".
  - Section 2 requires "Built with Muse Spark Open" to be displayed prominently in each product using the software or any Derivative, with no threshold and no internal-use carve-out.
  - Section 3: MaaS operators with more than $20M revenue must notify Meta and sign a deal.
  - No naming rule and no EU limits.
  - The AUP says the model "is not intended for individuals under the age of 18" and bars presenting outputs as human-generated.
  - — [BuildMVPFast (secondary summary of license)](https://www.buildmvpfast.com/blog/meta-muse-spark-open-license-self-host-2026), [Digital Applied](https://www.digitalapplied.com/blog/meta-muse-spark-open-open-weights-licence-hardware)
- **Llama 4 Community License (primary text read)**
  - "If you use the Llama Materials or any outputs or results of the Llama Materials to create, train, fine tune, or otherwise improve an AI model, which is distributed or made available, you shall also include 'Llama' at the beginning of any such AI model name".
  - You must also "prominently display 'Built with Llama'".
  - Companies with more than 700M MAU need a license from Meta.
  - — [GitHub LICENSE](https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE)
  - The EU restriction is in the AUP, not the license: Llama 4 multimodal rights are barred for EU-domiciled firms. — [BuildMVPFast comparison](https://www.buildmvpfast.com/blog/meta-muse-spark-open-license-self-host-2026)
- **Uncertain enforceability:** whether distillation creates a "derivative work" under copyright law is unsettled, so distillation clauses may be hard to enforce. — [OSI discussion](https://discuss.opensource.org/t/distillation-and-oss-licensing/1333)

### Inferences
- For NeuriRead's Stage 3, running a teacher to create training data is internal use. Every MaaS gate (Kimi K3/K3.1, Qwen3.8, Hy4, Mistral, MiniMax, Ergo, Muse, GLM-5.3) therefore does not apply, unless NeuriRead later resells API access to the model, or to the student (if the student counts as a "derivative work"; the licenses grant derivative-work rights).
- Display thresholds (100M MAU or $20M monthly revenue) are far above an early-stage edtech product.
- **Muse Spark Open should be excluded.** The student would become a Muse "Derivative" that must display "Built with Muse Spark Open" everywhere and is bound by an AUP saying the model is not intended for under-18s. NeuriRead serves school students.
- **Amazon Ergo's AUP has a similar under-18 caveat** and an EU AI Act Article 6 high-risk exclusion. Education is an Annex III area, so legal review would be needed. Combined with its coding focus and always-on reasoning, Ergo is a poor fit.
- **Llama 4** would force the student to be named "Llama-…". Together with its age, this rules it out.
- **Lowest legal risk:** pure MIT or Apache teachers. DeepSeek V4.1-Flash, Qwen3.5-397B, MiMo-V2.6-Pro, GLM-5.2/5.3-Flash, Inkling, Beam, Command A+, Gemma 4 31B, gpt-oss-120b and Nemotron 3 (OpenMDW) carry no naming or attribution obligation beyond keeping the license notice when redistributing weights.
- **Hosted-API terms are a separate question from model weight licenses.** For example, DeepSeek's or Moonshot's own API terms of service may differ from the weight license. Third-party hosts (Together, Fireworks, DeepInfra) generally pass the model license through. This was not verified here.

### Gaps
- I could not read the primary LICENSE text for Muse Spark Open, Amazon Ergo, Hy4 (to check territorial exclusions), Mistral Large 4, MiniMax-community or StepFun. The summaries above are secondhand.
- Whether the Qwen3.5 / DeepSeek / Moonshot first-party API terms of service restrict using API outputs to train competing models was not checked. The weight licenses do not.
- Gemma 4's Apache 2.0 status comes only from Google's blog. I did not check whether a separate Gemma prohibited-use policy still applies.

---

## 3. Size, context, self-host hardware, and hosted inference availability and prices

### Takeaway
Very few frontier teachers can realistically be self-hosted by a small team. Kimi K3.1 Pro, Qwen3.8-2.4T, Muse and Ergo need an 8x H200/B200-class node or more.

Hosted bulk inference is extremely cheap for the strongest MIT/Apache candidates:
- DeepSeek V4.1-Flash: about $0.05–0.15 in / $0.50–0.60 out per M tokens, with batch at $0.05 / $0.15
- MiMo-V2.6-Pro: $0.43 / $0.87
- Qwen3.5-397B: $0.50 / $3.60
- Hy4: $0.42 / $1.25

Kimi K3/K3.1 Pro output tokens cost $8.80–16 per M.

The best self-hostable fallbacks are DeepSeek V4.1-Flash (fits one 8x H200 node) and Qwen3.5-397B (8-GPU tensor parallelism).

### Cited Findings

**OpenRouter default-route prices (USD per M tokens, in / out, snapshot 30 Nov 2026)** — [BenchLM OpenRouter snapshot](https://benchlm.ai/hosts/openrouter)

| Model | In | Out | Context |
|---|---|---|---|
| DeepSeek V4.1 Flash | $0.051 | $0.57 | 1.05M |
| DeepSeek V4.1 Flash 1017 | $0.15 | $0.60 | 1.05M |
| Kimi K3 | $0.19 | $16.00 | 1.05M |
| Kimi K3.1 Pro | $0.25 | $8.80 | 1.05M |
| Kimi K2.6 | $0.65 | $3.41 | 262K |
| GLM 5.3 | $0.07 | $1.40 | 1.05M |
| GLM 5.3 Flash | $0.036 | $0.082 | 1.05M |
| Qwen3.5-397B-A17B | $0.50 | $3.60 | 262K |
| Qwen3.8 2.4T A95B | $2.00 | $6.00 | 1M |
| MiMo-V2.6 Pro | $0.43 | $0.87 | 1.05M |
| MiMo-V2.6 Flash | $0.14 | $0.28 | 1.05M |
| MiniMax M3 | $0.30 | $1.20 | 1.05M |
| MiniMax M3.1 Flash | $0.15 | $0.60 | 1.05M |
| Hy4 | $0.42 | $1.25 | 1.05M |
| Muse Spark Open | $1.25 | $4.25 | 1.05M |
| Mistral Large 4 | $0.70 | $2.10 | 1.05M |
| Gemma 4 31B | $0.20 | $0.40 | 262K |
| gpt-oss-120b | $0.05 | $0.25 | 131K |
| Nemotron 3 Ultra | $0.50 | $2.15 | 262K |
| Nemotron 3 Super 120B-A12B | $0.075 | $0.40 | 262K |
| Inkling | $1.00 | $4.05 | 1.05M |
| Beam 501B-A23B | $0.30 | $1.00 | 1.05M |
| Step 5 Preview | $1.00 | $2.70 | 1M |
| Command A+ | $0.30 | $1.50 | 192K |

- **OpenRouter batch rates** from the same snapshot: DeepSeek V4.1 Flash $0.05 / $0.15, GLM 5.3 Flash $0.023 / $0.068, gpt-oss-120b $0.03 / $0.14. — [BenchLM OpenRouter snapshot](https://benchlm.ai/hosts/openrouter)

**Conflicting price data**
- **GLM-5.3 on OpenRouter:** $0.07 / $1.40 (BenchLM) vs $1.188 / $4.18 (Digital Applied) vs $1.40 / $4.40 (ArtificialWatch and Tencent Cloud). — [Digital Applied](https://www.digitalapplied.com/blog/glm-5-3-weights-bespoke-license-not-mit), [ArtificialWatch](https://artificialwatch.com/open-weights), [Tencent Cloud](https://www.tencentcloud.com/document/product/1300/78937)
- **DeepSeek V4.1 Flash:** $0.10 / $0.50 (AgentsPulse) vs Tencent Cloud's $0.15 / $0.60 off-peak and $0.30 / $1.20 peak. DeepSeek's own off-peak rate is 50% of peak. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/), [DeepSeek](https://api-docs.deepseek.com/news/news260910)
- **Kimi K3.1 Pro:** $2 / $10 (ArtificialWatch) vs about $1.78 / $9.28 (Tencent Cloud). — [ArtificialWatch](https://artificialwatch.com/open-weights)

**First-party prices**
- Amazon Bedrock Ergo: $1.00 / $3.00 global, $1.10 / $3.30 US geo. — [Digital Applied](https://www.digitalapplied.com/blog/amazon-ergo-open-weights-price-licence)
- Tencent Hy4 API: $0.834 / $2.501, with a 50% TokenHub discount through 31 Dec. — [ibl.ai](https://ibl.ai/blog/tencent-hy4-full-release-licence-maas-terms.md)
- Mistral Large 4 at release: $0.70 / $2.10 (cached input $0.07). — [LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)
- Qwen3.5-122B-A10B on OpenRouter (Apr 2026): $0.26 / $2.08. — [search summary](https://jeongsk-2ndbrain.pages.dev/comparisons/2026-04-24-openrouter-model-pricing-comparison)

**Provider coverage**
- Muse Spark Open: Baseten, Fireworks, Groq (limited preview), Modal, Nebius, OpenRouter, Together, plus SageMaker, Vertex and Foundry. — [Digital Applied](https://www.digitalapplied.com/blog/meta-muse-spark-open-open-weights-licence-hardware)
- Mistral Large 4: Mistral API, OpenRouter, NVIDIA NIM, Microsoft Foundry. — [LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)
- DeepSeek V4.1 Flash 1017: about 30 OpenRouter hosts. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)

**Self-hosting footprints (sourced)**
- **DeepSeek V4.1-Flash:** about 511 GB on disk (routed experts in MXFP4, the rest MXFP8). vLLM VRAM minimum is 614 GB: it "fits one GB200 NVL4 tray (768 GB) at TP4, or one 8-GPU H200 node (1128 GB)". — [vLLM recipes](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)
- **Kimi K3.1 Pro:** about 1.56–1.7 TB at 4-bit and an 8-GPU H200/B200/B300 node. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/), [braindetox](https://braindetox.kr/en/posts/kimi_k3_1_pro_weights_released.html)
- **Hy4:** FP8 checkpoint about 786 GB (more than an 8x H100's 640 GB). The vLLM recipe uses TP8 on larger GPUs. — [ibl.ai](https://ibl.ai/blog/tencent-hy4-full-release-licence-maas-terms.md)
  - AgentsPulse gives about 462 GB at 4-bit and says it runs on a DGX Station. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)
- **Muse Spark Open:**
  - NVFP4: about 530 GB, needs 4 Blackwell Ultra or 8x H200; the card asks for at least 700 GB VRAM.
  - BF16: about 1.5–1.6 TB, at least 2 TB VRAM.
  - A 2-bit GGUF is about 300 GB.
  - — [Digital Applied](https://www.digitalapplied.com/blog/meta-muse-spark-open-open-weights-licence-hardware)
- **Amazon Ergo:** MXFP4 626 GB, MXFP8 1.17 TB, BF16 2.22 TB. — [Digital Applied](https://www.digitalapplied.com/blog/amazon-ergo-open-weights-price-licence)
- **Mistral Large 4:** FP8 about 1,060 GB, NVFP4 about 610 GB, vLLM at TP8. — [LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)
- **Qwen3.8-2.4T:** Unsloth GGUF is 4.89 TB (BF16), 1.31 TB (4-bit), 657 GB (2-bit). The practical floor is 410 GB of RAM+VRAM. NVIDIA served FP8 on a GB300 NVL72 rack. — [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/qwen3-8-2-4t-a95b-alibaba-open-weights-its-max-tier-flagship/)
- **GLM-5.3:** about 245 GB at 2-bit and about 810 GB at 8-bit (Unsloth). AgentsPulse says "two DGX Stations" with NVFP4. — [Digital Applied](https://www.digitalapplied.com/blog/glm-5-3-weights-bespoke-license-not-mit), [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)
- **Qwen3.5-397B:** quantized needs about 256 GB RAM (512 GB comfortable). The model card's serving examples use 8-way TP. — [search summary](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894), [HF](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- **MiniMax M3.1 Flash** fits a 512 GB Mac Studio. **Qwen 3.8 27B** fits a 64 GB Mac mini. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)
- **Gemma 4 31B:** BF16 fits one 80 GB H100. **gpt-oss-120b** runs on a single 80 GB GPU. — [Google](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/), [OpenAI](https://openai.com/index/introducing-gpt-oss/)

### Inferences

**Rule-of-thumb weight memory** (FP8 about 1 GB per B params; INT4 about 0.5–0.6 GB per B params; plus KV cache and activations):

| Model | FP8 / INT4 weights | Fits on |
|---|---|---|
| Qwen3.5-397B | ~400 GB / ~220 GB | 8x H100-80 (FP8) or 4x H100 / a 256–512 GB Mac (INT4) |
| MiMo-V2.6-Pro (1.02T) | ~1 TB / ~560 GB | 8x H200 at INT4 |
| GLM-5.3 (753B) | ~753 GB / ~420 GB | 8x H200 |
| Nemotron 3 Ultra (550B) | ~550 GB / ~300 GB | 8x H100 at FP8 is tight |
| Command A+ (218B) | ~218 GB / ~120 GB | 4x H100 (FP8) or 2x H100 (INT4) |
| Beam (501B) | ~500 GB / ~275 GB | — |

**Illustrative Stage 3 generation cost (hosted)**
Assumptions: about 200 textbooks × 400 pages × about 400 words, roughly 43M source tokens. Prompts and multiple tasks inflate this to about 130M input tokens. Non-thinking output is about 65M tokens.

| Model | Approx. cost (non-thinking) |
|---|---|
| DeepSeek V4.1-Flash | ~$45 (rises to ~$150–200 if thinking triples output) |
| MiMo-V2.6-Pro | ~$115 |
| Qwen3.5-397B | ~$300 |
| GLM-5.3 at $1.40 / $4.40 | ~$470 |
| Kimi K3.1 Pro (no documented non-thinking mode, default effort "max", ~3× output) | ~$1,700+ |

Conclusion: teacher API cost is negligible compared with human review cost, except for Kimi K3/K3.1. Hosted batch is far cheaper than renting an 8x H200 node for a one-off run.

**Hosts.** Groq and Cerebras were not found serving the large 2026 teachers in my sources, apart from a Groq limited preview of Muse Spark Open. Their historical strength (gpt-oss-120b, Llama) is in smaller models.

### Gaps
- Per-provider (Together, Fireworks, DeepInfra, Groq, Cerebras) pricing pages for DeepSeek V4.1-Flash, Qwen3.5-397B and MiMo-V2.6-Pro were not fetched. Only OpenRouter aggregate prices are available, and they conflict across snapshots.
- Official FP8 VRAM requirements for Qwen3.5-397B, MiMo-V2.6-Pro, Nemotron 3 Ultra and Inkling were not found. The figures above are computed estimates.
- Batch/flex API discounts from DeepSeek, Alibaba and Xiaomi first-party APIs were not verified.

---

## 4. Quality evidence relevant to NeuriRead (instruction following, writing, faithfulness/hallucination, JSON, multilingual/Indian)

### Takeaway
Task-relevant evidence is thin and mostly vendor-reported. The best independent signals are:
- **Instruction following:** MiniMax-M3 is tied for top on AA IFBench (82.9%), with Nemotron 3 Ultra at about 81.4%.
- **Instruction following with full card data:** Qwen3.5-397B has IFEval 92.6 / IFBench 76.5 and 201 languages.
- **Writing:** GLM-5.3 and Kimi K3 lead open-weights writing (EQ-Bench Creative Writing v3 #3 and #2; arena creative writing #13 and #23).
- **Calibration:** Kimi K2.6 and MiMo V2.5 Pro have positive AA-Omniscience scores, while DeepSeek V4 Pro is at −10 and so more prone to confident errors.
- **Hallucination:** Command A+ has one of the lowest AA hallucination rates (14%).

No reliable JSON-validity benchmark covers these models.

### Cited Findings

**Instruction following**
- AA IFBench: Grok 4.3 (medium) 83.3%, then Grok 4.20 0309 (Reasoning) 82.9% and **MiniMax-M3** 82.9%. — [Artificial Analysis IFBench](https://artificialanalysis.ai/evaluations/ifbench)
- BenchLM snapshot (10 Sep 2026): MiniMax M3 82.9%, **Nemotron 3 Ultra 81.4%**, Grok 4.3 81.3%. The top models are within 1.6 points of each other. — [BenchLM IFBench](https://benchlm.ai/benchmarks/aaifbench)
- Qwen3.5-397B-A17B (vendor): IFEval 92.6, IFBench 76.5, MultiChallenge 67.6. — [HF](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- Kimi K3.1 Pro's model card reports no IFEval, IFBench or MultiChallenge scores. — [HF](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- DeepSeek's V4.1-Flash benchmark numbers appear only as images in its news post. — [DeepSeek](https://api-docs.deepseek.com/news/news260910)

**Writing quality**
- **EQ-Bench Creative Writing v3** (data collected 1 Sep 2026): kimi-k3 ranked #2 overall (Elo 2070.8; rubric 84.25; slop 1.3). GLM-5.3 ranked #3 (Elo 2062.4; rubric 85.20; slop 1.2).
- **arena.ai Creative Writing** (snapshot 27 Aug 2026): glm-5.3-max #13 (1467±18) and kimi-k3-max #23 (1458±11).
- The top open model sits 45.3 Elo behind #1 on EQ-Bench and 38 behind on arena.
- — [Digital Applied](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree)
- DeepSeek V4 Pro is called the "best open-weights creative model" (EQ-bench 75) by one secondary composite ranking site. — [OrcaRouter](https://www.orcarouter.ai/best/creative)
- LMArena: the official text leaderboard mirror I found was dated 23 Dec 2025. A third-party aggregator claims data through Sep 2026 with Kimi K3 as the top open model (score 1484.8). Its method is unverified. — [LMArena](https://lmarena.ai/leaderboard/text), [llmrun.dev](https://llmrun.dev/benchmark/lmarena-text)
- Gemma 4 31B was claimed as the #3 open model on Arena text at launch (vendor claim). — [Google](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)

**Faithfulness and hallucination**
- **AA-Omniscience** (scale −100 to 100; negative means more wrong answers than right; 30 Apr 2026): Kimi K2.6 +6, MiMo V2.5 Pro +4, DeepSeek V4 Pro (max effort) −10. — [Artificial Analysis](https://www.artificialanalysis.ai/articles/recent-open-weights-model-launches)
- **AA-Omniscience hallucination rate** (lower is better): the lowest include MiniCPM5-1B at 1%, G9v3-3B at 12% and **Command A+ at 14%**, versus the best proprietary model, Grok 4.20 v2, at 17%. — [Artificial Analysis Omniscience](https://artificialanalysis.ai/evaluations/omniscience)
- **Vendor-reported hallucination**
  - Hy4: the internal search-eval hallucination rate fell from 15.76% (preview) to 5.45% (full release). — [ibl.ai](https://ibl.ai/blog/tencent-hy4-full-release-licence-maas-terms.md)
  - Kimi K3.1 Pro: internal Kimi Hallucination Benchmark (Hard) is 5.4 without tools and 8.3 with tools. — [HF](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- **Vectara HHEM** leaderboard (summarization faithfulness, the closest proxy for rewriting fidelity) was last updated 11 May 2026 according to its README. Rows for current open models were not retrieved. — [Vectara GitHub](https://github.com/vectara/hallucination-leaderboard/)

**Blind human preference and general quality**
- In a blind evaluation by 213 finance professionals (vendor-run by Tencent), Hy4 scored 3.04/4, DeepSeek-V4.1-Flash-1017 2.97, and Kimi K3.1 Pro and GLM-5.3 2.68 each. — [ibl.ai](https://ibl.ai/blog/tencent-hy4-full-release-licence-maas-terms.md)
- Mistral Large 4: AA Intelligence Index v5 of 26 (independent), described as weaker than the Chinese leaders. — [LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)
- **Amazon Ergo** is coding-focused. Amazon itself expects "lower relative scores on general knowledge and scientific reasoning", and the source does not cover general writing. — [Digital Applied](https://www.digitalapplied.com/blog/amazon-ergo-open-weights-price-licence)

**Structured output (JSON)**
- DeepSeek V4.1-Flash wraps tool calls "in DSML tag blocks rather than JSON fences". The vLLM recipe does not document structured-output/JSON support. — [vLLM recipes](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)

**Multilingual and Indian languages**
- Qwen3.5-397B supports 201 languages and dialects. Scores: MMMLU 88.5, MMLU-ProX 84.7, INCLUDE 85.6, WMT24++ 78.9. Indian languages are not named. — [HF](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- Sarvam-105B(-1711) is trained on the 10 most-spoken Indian languages plus English, with a tokenizer for all 22 scheduled languages and 12 scripts. Apache 2.0. — [Sarvam docs](https://docs.sarvam.ai/api/models/sarvam-105b), [Sarvam blog](https://www.sarvam.ai/blogs/sarvam-105b-1711/)

**Distillation precedent**
- Xiaomi shipped MiMo-V2.6-Distill-Qwen-9B, a Qwen3.5-9B student distilled from MiMo-V2.6, alongside the teacher. — [eWeek DE](https://www.eweek.com/de/news/xiaomi-veroeffentlicht-mimo-v2-6-als-open-source-mit-pro-flash-und-9b-ki-modellen/)
- Meta's Muse Glimmer (30B) was distilled from Muse Spark. — [The New Stack](https://thenewstack.io/meta-glimmer-distillation-enterprise/)

### Inferences
- **Writing quality** (fluent, natural explanations of idioms and implicit meaning): the GLM-5.3 and Kimi K3 lines have the strongest independent open-weights evidence. GLM-5.3 is far cheaper and has a lighter license.
- **Strict constraint adherence** ("keep every key term", "output only this JSON schema"): MiniMax-M3, Nemotron 3 Ultra and Qwen3.5-397B have the best published IF numbers.
- **Faithfulness risk:** DeepSeek V4 Pro's negative Omniscience score suggests a higher tendency toward confident errors. For rewriting with source text in context, a summarization-faithfulness test (HHEM-style) matters more than closed-book Omniscience. NeuriRead should run its own fidelity eval: key-term retention, entailment checks and NLI between original and adapted text, on about 100 textbook passages per candidate.
- **JSON reliability:** without public JSON-validity benchmarks, enforce schemas with constrained decoding (vLLM/SGLang guided JSON, or provider `response_format` JSON-schema modes where supported) and validate with Python, consistent with the LLM-JSON/Python split.
- **Indian languages:** Qwen3.5's 201-language coverage makes it the most future-proof single teacher. Sarvam-105B is the specialist option for Indic data. It is not a frontier English writer, but it is Apache 2.0 and could serve as a second teacher for Indic data later.

### Gaps
- No current (Dec 2026) LMArena text ranks for open models were retrieved from the official site.
- No IFBench scores were found for DeepSeek V4.1-Flash, Kimi K3.1 Pro, GLM-5.3, MiMo-V2.6, Hy4 or Muse. The AA page chart was not text-extractable.
- No Vectara HHEM rows for 2026 open models.
- No text-simplification or readability benchmarks (for example, SARI, or LLM-judge plain-language evals) were found for any 2026 open model.
- No Indian-language benchmark comparison of DeepSeek, Kimi, GLM or MiMo was found.

---

## 5. Reasoning vs non-reasoning modes: is thinking needed or harmful for rewriting?

### Takeaway
Research shows that explicit chain-of-thought often *reduces* instruction-following accuracy on rule-verifiable constraints. It also multiplies output-token cost. For NeuriRead's rewriting and JSON tasks, use a non-thinking or low-effort mode by default. Reserve thinking for hard inference items, such as making implicit meaning explicit, and A/B test it on the fidelity metrics.

Teachers that let you turn thinking off are therefore preferable:
- Qwen3.5-397B (`enable_thinking: False`)
- DeepSeek V4.1-Flash (`thinking: false` or `reasoning_effort: "none"`)

Kimi K3.1 Pro (no documented non-thinking mode, default "max"), Qwen3.8-2.4T (thinking required, default "xhigh"), Amazon Ergo ("always reasons") and gpt-oss (reasoning-only, with effort levels) are less suitable or more expensive.

### Cited Findings
- **"When Thinking Fails: The Pitfalls of Reasoning for Instruction-Following in LLMs"** (Li et al., NeurIPS 2025) tested 15 models on IFEval and ComplexBench.
  - "Explicit CoT reasoning can significantly degrade instruction-following accuracy".
  - CoT diverts "constraint attention" away from instruction tokens, over-focuses on high-level content and introduces unnecessary content.
  - Selective reasoning (classifier-selective) recovers much of the loss.
  - — [arXiv 2505.11423](https://arxiv.org/abs/2505.11423), [NeurIPS](https://neurips.cc/virtual/2025/poster/115354)
- **"When Built-in Thinking Helps and Hurts: Constraint-Level Error Shifts in Instruction Following"** (arXiv 2606.09662, 2026) studies built-in thinking modes on IFEval per constraint type, including Hunyuan models. I only saw the abstract and setup, not its headline numbers. — [arXiv 2606.09662](https://arxiv.org/html/2606.09662v1)

**Mode controls by model**
- **Qwen3.5-397B:** thinking is on by default. Disable it with `chat_template_kwargs: {"enable_thinking": False}`. The `/think` and `/nothink` soft switches are not officially supported. — [HF](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- **DeepSeek V4.1-Flash:** `thinking` / `enable_thinking` boolean. `reasoning_effort` accepts low, high, xhigh, max or 1–100, and "none" turns thinking off. The default is thinking on at effort 50. — [vLLM recipes](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)
- **Kimi K3.1 Pro:** `reasoning_effort` accepts low, high or max (default "max"). No non-thinking or instant mode is described. — [HF](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- **Qwen3.8-2.4T-A95B:** "Thinking mode is required for all interactions". `reasoning_effort` accepts low, medium or xhigh (default). Max reasoning length is 262,144 tokens. — [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/qwen3-8-2-4t-a95b-alibaba-open-weights-its-max-tier-flagship/)
- **Amazon Ergo** "always reasons", which "uses output tokens on easy ones". — [Digital Applied](https://www.digitalapplied.com/blog/amazon-ergo-open-weights-price-licence)
- **Mistral Large 4** has low, medium and high reasoning settings. — [LetsDataScience](https://letsdatascience.com/blog/mistral-large-4-weights-out-resellers-need-license)
- **Muse Spark Open's** model card default is "xhigh" effort (Meta's example code uses "low"). — [Digital Applied](https://www.digitalapplied.com/blog/meta-muse-spark-open-open-weights-licence-hardware)
- **gpt-oss-120b** is an open-weight *reasoning* model. — [OpenAI](https://openai.com/index/introducing-gpt-oss/)

**Verbosity and cost signals**
- MiniMax M3.1 Flash used about 32,000 tokens per question on the Plotly benchmark. — [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/)
- DeepSeek's 1017 update explicitly "reduces task execution time and output length". — [TechNode](https://technode.com/2026/10/19/deepseek-releases-v4-1-flash-1017-with-stronger-coding-and-agent-capabilities/)
- Kimi K3 output costs $16 per M tokens on OpenRouter. — [BenchLM OpenRouter snapshot](https://benchlm.ai/hosts/openrouter)

### Inferences
- **Never put teacher reasoning traces into the student's training targets.** The student should learn direct JSON output, and reasoning traces inflate sequence length and QLoRA cost. If thinking is used, strip `<think>` content before saving.
- **Suggested policy:**
  - Non-thinking for sentence simplification, glossary, key points and preview.
  - Low-effort thinking only for implicit-meaning and figurative-language explanations, and only if an A/B test on about 100 passages shows a fidelity or quality gain.
  - Teacher-side self-check passes (a second non-thinking call that verifies key-term retention) can replace expensive thinking.
- **Reasoning-only teachers** (Kimi K3.1 Pro, Qwen3.8-2.4T, Ergo) inflate cost 3–10x on output-heavy rewriting without evidence of better instruction adherence.

### Gaps
- No study was found that measures thinking vs non-thinking specifically on text simplification or plain-language rewriting fidelity.
- The headline numbers of arXiv 2606.09662 were not retrieved.

---

## 6. Overall ranking: fitness as a NeuriRead distillation teacher (synthesis)

### Takeaway
The best overall teacher is **DeepSeek V4.1-Flash (1017)**: MIT license, frontier-tier open model, very cheap, non-thinking toggle, self-hostable on one 8x H200 node.

Pair it with, or A/B it against:
- **Qwen3.5-397B-A17B:** Apache 2.0, best documented IFEval/IFBench, 201 languages, non-thinking toggle.
- **GLM-5.3:** best independent open-weights *writing* evidence, near-MIT license. GLM-5.3-Flash or GLM-5.2 if pure MIT is required.

**MiMo-V2.6-Pro** (MIT, very cheap) and **MiniMax-M3** (top IFBench, light custom license) are strong alternates. **Kimi K3.1 Pro** is the strongest open model overall, but it is costly per output token and lacks a non-thinking mode. Use it only for a small "gold" subset or as a judge.

**Avoid:**
- Muse Spark Open: derivative attribution and an under-18 AUP.
- Amazon Ergo: always reasons, coding focus, under-18 AUP.
- Llama 4: "Llama" naming rule, superseded.
- Qwen3.8-2.4T: thinking required, $6/M output.
- Command A / Command A Reasoning (original): CC-BY-NC.
- Step 5 Preview and ERNIE 5.5 Flash Preview: disputed licenses, preview status.

### Cited Findings
(All supporting facts are cited in sections 1–5; key anchors are repeated here.)
- **DeepSeek V4.1-Flash (1017):** MIT. #1 on BenchLM's open list, top 3 on the AA and ArtificialWatch open indices. $0.051–0.15 in / $0.57–0.60 out on OpenRouter. Fits an 8x H200. — [ArtificialWatch](https://artificialwatch.com/open-weights), [AgentsPulse](https://agentspulse.github.io/tutorials/best-open-weight-models/), [BenchLM OpenRouter](https://benchlm.ai/hosts/openrouter), [vLLM](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)
- **Qwen3.5-397B-A17B:** Apache 2.0, IFEval 92.6 / IFBench 76.5, 201 languages, thinking toggle, $0.50 / $3.60. — [HF](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), [BenchLM OpenRouter](https://benchlm.ai/hosts/openrouter)
- **GLM-5.3:** EQ-Bench CW v3 #3 and arena CW #13 (glm-5.3-max). The license only gates MaaS operators with more than $10B revenue. — [Digital Applied writing](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree), [Digital Applied license](https://www.digitalapplied.com/blog/glm-5-3-weights-bespoke-license-not-mit)
- **MiMo-V2.6-Pro:** MIT, AA index 46 (#1 open at release), $0.43 / $0.87. — [The Batch](https://www.deeplearning.ai/the-batch/an-unexpected-open-weights-leader), [BenchLM OpenRouter](https://benchlm.ai/hosts/openrouter)
- **MiniMax-M3:** AA IFBench 82.9%, $0.30 / $1.20, minimax-community license. — [AA IFBench](https://artificialanalysis.ai/evaluations/ifbench)
- **Kimi K3.1 Pro:** top open model on the AA index (47). License permits internal use and derivatives. Default reasoning effort "max", $8.80 per M output. — [HF LICENSE](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE), [BenchLM OpenRouter](https://benchlm.ai/hosts/openrouter)

### Inferences

**Tiered fitness ranking**

| Rank | Model | License | Why | Caveat |
|---|---|---|---|---|
| 1 | DeepSeek V4.1-Flash-1017 | MIT | Top-3 open quality, cheapest, thinking toggle, self-hostable | Calibration of V4-line (Omniscience −10 on V4 Pro); JSON via constrained decoding |
| 2 | Qwen3.5-397B-A17B | Apache 2.0 | Best documented IF, 201 languages, thinking toggle, mature ecosystem | Feb 2026 vintage; lower overall index than late-2026 models |
| 3 | GLM-5.3 (or GLM-5.3-Flash / 5.2 for pure MIT) | Near-MIT | Best open writing evidence | Price data conflicting; no IF numbers found |
| 4 | MiMo-V2.6-Pro | MIT | Very cheap frontier quality | No writing or IF evidence found |
| 5 | MiniMax-M3 / M3.1 Flash | Custom (>$20M gate) | Top IFBench, cheap | Verbose (M3.1 Flash ~32K tokens per question); license custom |
| 6 | Tencent Hy4 | Hy License 1.0 | Strong blind preference (vendor), low vendor-reported hallucination, cheap | Check territorial clauses; Hy4-Preview is Apache 2.0 |
| 7 | Kimi K3.1 Pro | Custom, OK for internal use | Strongest open model | Expensive output; no non-thinking mode; 1.56 TB weights. Use as judge or gold-set generator |
| 8 | Nemotron 3 Ultra | OpenMDW | US-origin, IFBench ~81.4 | Lower general index |
| 9 | Inkling / Beam | Apache 2.0 | US-origin | Little task-relevant evidence |
| 10 | Command A+ | Apache 2.0 | Low AA hallucination rate (14%), 218B (cheapest of the >200B models to self-host) | Lower index (37) |
| 11 | Mistral Large 4 | Ecosystem license | EU vendor | Lower quality (AA index 26) |
| 12 | Gemma 4 31B / gpt-oss-120b | Apache 2.0 | Cheap baselines | Too weak to be the primary teacher for nuanced rewriting; gpt-oss is reasoning-only |

**Exclude:** Muse Spark Open, Amazon Ergo, Llama 4, Qwen3.8-2.4T, Command A (original), Step 5 Preview, ERNIE 5.5 Flash Preview.

**Practical recommendation:** run a bake-off of the top 4–5 on about 100 representative textbook passages in non-thinking mode with JSON-schema-constrained decoding. Score on:
- key-term retention
- entailment/NLI fidelity
- readability delta
- human ratings from the neurodivergent-education reviewers

Optionally ensemble (for example, DeepSeek for simplification and GLM-5.3 for figurative-language explanations), or use Kimi K3.1 Pro as an LLM-judge to filter.

**Data-sovereignty note:** all of the top 6 are Chinese-origin. If customers or institutions object, the US-origin permissive alternatives are Nemotron 3 Ultra (OpenMDW), Inkling or Beam (Apache 2.0), and gpt-oss-120b / Gemma 4 31B as weaker fallbacks. Self-hosting any open model avoids sending textbook content to Chinese APIs.

### Gaps
- No head-to-head evaluation of these teachers on text simplification, figurative-language explanation or plain-language rewriting exists in the sources found. The ranking blends general indices, IF and writing proxies, license and cost, and must be validated by NeuriRead's own bake-off.
- License texts for several candidates (MiniMax-community, Hy License 1.0, Mistral Ecosystem, Ergo, Muse) were not read in primary form.
- Rapid release cadence: MiniMax M4, GLM 5.4, Step 5 and DeepSeek V4.1-Pro were announced or pending as of 6 Dec 2026 and may change the ranking within weeks.
