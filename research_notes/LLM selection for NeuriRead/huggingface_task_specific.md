# Hugging Face task-specific models, adapters and datasets for NeuriRead (simplification, figurative language, accessibility rewriting, fidelity checking)

Method note (applies to all sections): download/like/license/size figures were pulled directly from the Hugging Face Hub API on 2026-12-06. "30d" = downloads in the last 30 days (the Hub's default `downloads` field); "all" = all-time downloads (`downloadsAllTime`). Licenses are the card/tag values unless stated otherwise. GitHub stars/licenses come from the GitHub REST API on the same date. Paper claims are from arXiv abstracts or ACL Anthology pages.

## 1. Text simplification / plain-language / lay-summary models on HF: what exists and what is still useful vs. superseded by general LLMs

### Takeaway
The HF simplification-model landscape is dominated by small 2021–2023 seq2seq checkpoints (T5/BART/Flan-T5/GPT-2) trained on Wikipedia→Simple Wikipedia or lay-summary data. They have low usage, are sentence- or summary-oriented, and their training data rewards deletion, which conflicts with NeuriRead's "every concept and key term survives" rule. No strong, widely used 2024–2026 LLM fine-tune for simplification exists on HF. The useful items are a few reference systems (Keep-It-Simple, the Simplify-This Flan-T5 set, split-and-rephrase T5), and some recent small-LLM QLoRA projects that serve as architectural precedents rather than checkpoints to adopt.

### Cited Findings

**Evidence on fine-tuned simplifiers vs. LLMs**
- BLESS benchmarked 44 LLMs (few-shot only) on sentence simplification. The best LLMs perform comparably to state-of-the-art dedicated simplification baselines, and closed-weight models beat open-weight ones (2023). The authors caution that common automatic metrics can be insensitive among high-quality outputs. — [BLESS, arXiv 2310.15773](https://arxiv.org/abs/2310.15773v1)
- An error-based human evaluation of GPT-4, Qwen2.5-72B and Llama-3.2-3B found that LLMs generally produce fewer erroneous simplifications than the previous state of the art (a fine-tuned Control-T5). GPT-4 and Qwen2.5-72B still struggle with lexical paraphrasing, and existing automatic metrics have difficulty assessing LLM simplifications. — [arXiv 2403.04963](https://arxiv.org/pdf/2403.04963)
- Simplify-This (Jan 2026) compared prompted vs. fine-tuned encoder–decoder LLMs. Fine-tuned models "consistently deliver stronger structural simplification", while prompting "often attains higher semantic similarity scores yet tends to copy inputs". Human evaluation favoured fine-tuned outputs. Code, cleaned data and checkpoints are released. — [arXiv 2601.05794](https://www.arxiv.org/pdf/2601.05794)
- In the TSAR 2025 shared task (simplify English paragraphs to a target CEFR level), most of the 48 submissions from 20 teams were LLM-based. Organisers concluded that LLMs perform well, but dependable control often needs multi-iteration pipelines, and systems are starting to saturate automatic metrics. No training data was provided. A 100-paragraph CEFR reference set and a CEFR classifier were released. — [TSAR 2025 findings, ACL Anthology](https://aclanthology.org/2025.tsar-1.8)
- "Evaluating Factuality in Text Simplification" found that both references in standard simplification datasets and model outputs contain inserted unsupported statements and omissions of key information that existing metrics do not capture. — [Devaraj et al., arXiv 2204.07562](https://arxiv.org/abs/2204.07562)

**Classic / named simplification systems**
- **Keep It Simple (KiS)**: `philippelaban/keep_it_simple`, Apache-2.0, ~380M-param causal LM (text-generation pipeline), 248 downloads (30d), 18,261 (all). Paragraph-level, unsupervised, trained with a reward that balances fluency, salience and simplicity. It beat supervised baselines by more than 4 SARI on English news and helped people finish a comprehension task about 18% faster. Code is Apache-2.0 on GitHub (39 stars, last push 2023). — [HF card](https://huggingface.co/philippelaban/keep_it_simple); [KiS paper arXiv 2107.03444](https://arxiv.org/abs/2107.03444); [GitHub](https://github.com/tingofurro/keep_it_simple)
- **MUSS** (Facebook, multilingual unsupervised sentence simplification) is **not on HF**: `facebook/muss` returns 401. The GitHub repo is archived (last push 2023-02) and the README states "The MUSS license is CC-BY-NC", which rules out commercial use. — [GitHub facebookresearch/muss](https://github.com/facebookresearch/muss); [MUSS paper arXiv 2005.00352](https://arxiv.org/abs/2005.00352)
- **Control-T5 style large checkpoints**: `douy/T5-11B-Ctrl-Simplification` (Apache-2.0, 334 all-time downloads) and `douy/T5-3B-Ctrl-Simplification` (no license tag, 78 all-time), both from 2023-07. Usage is negligible. — [HF douy/T5-11B](https://huggingface.co/douy/T5-11B-Ctrl-Simplification); [HF douy/T5-3B](https://huggingface.co/douy/T5-3B-Ctrl-Simplification)
- **Simplify-This family** (2025-09/2026-01, Apache-2.0): `eilamc14/flan-t5-large-text-simplification` (783M), plus t5-base/large, bart-base/large, flan-t5-base, pegasus and prophetnet variants. All are trained on `eilamc14/wikilarge-clean`, use the input format `Simplify: <sentence>`, and are English and sentence-level. The card warns they may "over-simplify (drop important details)" and carry an encyclopedic domain bias. Downloads are 10–56 (30d). — [HF card](https://huggingface.co/eilamc14/flan-t5-large-text-simplification); [GitHub eilamc14/Simplify-This](https://github.com/eilamc14/Simplify-This)
- Other generic T5/BART simplifiers have low traction (≤200 downloads in 30d), for example `mrm8488/t5-small-finetuned-text-simplification` (Apache-2.0, 2022), `mrm8488/t5-base-finetuned-turk-text-simplification`, `bogdancazan/t5-small-wikilarge-text-simplification` and `WilliamAboucaya/bart-*-simplification-wikilarge-original` (2024). — [HF search "simplification"](https://huggingface.co/models?search=simplification&sort=downloads)
- `pabRomero/BART-Firefox-Simplification-{Elementary,Secondary,Advanced}` are three level-targeted bart-base (139M) models, Apache-2.0, from 2025-02, with 106–156 downloads (30d) each and an ONNX export of the Secondary variant. — [HF card](https://huggingface.co/pabRomero/BART-Firefox-Simplification-Secondary)

**Scientific / medical / lay-summary models (closest domain to academic text)**
- `pszemraj/long-t5-tglobal-base-sci-simplify` is a LongT5-base (248M), Apache-2.0, fine-tuned on PLOS lay summaries. It has by far the most downloads of any "simplify" model: 222,430 (30d) and 1,087,559 (all). It is a **summariser**: ROUGE-1 49.1 with average output length about 399 tokens. The card says generalisation outside biomedical papers "has to be evaluated". eLife and XL variants also exist. — [HF card](https://huggingface.co/pszemraj/long-t5-tglobal-base-sci-simplify); [eLife variant](https://huggingface.co/pszemraj/long-t5-tglobal-base-sci-simplify-elife)
- `haining/scientific_abstract_simplification` (Scientific Abstract Simplification, SAS) is a Flan-T5-large (783M), MIT, trained on PNAS abstract→significance-statement pairs with "multi-instruction pretuning". It uses the instruction prefix "summarize, simplify, and contextualize:" and has 53,485 all-time downloads and 24 likes. — [HF card](https://huggingface.co/haining/scientific_abstract_simplification)
- `sambydlo/bart-large-scientific-lay-summarisation` and `afnanmmir/t5-base-abstract-to-plain-language` are small 2023 lay-summary fine-tunes with low use (≤109 downloads in 30d). — [HF search "lay summar"](https://huggingface.co/models?search=lay%20summar)
- `gulsmyigit/cochrane-simplification-finetuned-Llama-3.1-8B-Instruct` (2026-04) is a Llama-3.1-8B fine-tune on Cochrane simplification. It has 59 all-time downloads, no license tag (the Llama 3.1 license applies) and no eval on the card. — [HF](https://huggingface.co/gulsmyigit/cochrane-simplification-finetuned-Llama-3.1-8B-Instruct)
- `subha-roy/legal-simplification-mistral-v3-7b` (2024) and the `areegtarek/*-Radiology-Simplify` 7B models (2023) are domain LLM fine-tunes with single-digit to low-double-digit monthly downloads. — [HF search "simplif"](https://huggingface.co/models?search=simplif&sort=downloads)

**Sentence-structure tools (split-and-rephrase)**
- `unikei/t5-base-split-and-rephrase` splits complex sentences into shorter ones. License bigscience-openrail-m, 1,470,976 all-time downloads but only 93 (30d), so it was heavily used earlier and is little used now. — [HF](https://huggingface.co/unikei/t5-base-split-and-rephrase)

**Recent small-LLM QLoRA precedents (2026)**
- `reyanshgupta/steady-simplifier-e2b-v2-GGUF` (created 2026-12-05, Gemma license) is a Gemma 4 E2B QLoRA (Unsloth; r16, alpha 32, 2 epochs) that simplifies web pages for **older adults**. It outputs JSON, and application code checks that every label is grounded in the element's own text. Training used 6,610 pages from 426 sites, labelled by two LLMs and kept only where the two agreed on at least 2 of their top-3 actions (84% agreement). Test sites were held out by domain. Trained in 105 minutes on one laptop GPU, exported as Q4_K_M (3.4 GB). — [HF card](https://huggingface.co/reyanshgupta/steady-simplifier-e2b-v2-GGUF)
- `bentdixon/qwen2.5-1.5b-easy-read-lora` (2026-10) has no license and 52 all-time downloads. `piksl/leichte-sprache-t5-small` (77M, 2026-06) has no license and 35 all-time downloads. — [HF easy-read LoRA](https://huggingface.co/bentdixon/qwen2.5-1.5b-easy-read-lora); [HF Leichte Sprache T5](https://huggingface.co/piksl/leichte-sprache-t5-small)
- Readability-controlled RL experiments exist, such as `Yuhan123/ppo-reading-level-7th-grade-*` and the pairwise "reading-level reward" models (2025, Apache-2.0), but they have single-digit downloads and no documented evaluation. — [HF search "grade level"](https://huggingface.co/models?search=grade%20level)
- Non-English easy-read / plain-language checkpoints exist for Spanish (`CLARA-MeD/mt5-simplification-spanish`, `mirari/mt5-base-finetuned-easy-read` Apache-2.0), Dutch (`BramVanroy/ul2-*-dutch-simplification-mai-2023`), Portuguese, Russian, French and Hebrew, all with low use. — [HF search "simplification"](https://huggingface.co/models?search=simplification&sort=downloads); [HF search "easy read"](https://huggingface.co/models?search=easy%20read)

### Inferences
- For NeuriRead's generation tasks (literal rewriting, making implicit meaning explicit, study aids, sentence restructuring), none of the HF simplification checkpoints is a credible production model or a better QLoRA starting point than a general instruct model (Qwen/Llama/Gemma 3–8B). They are sentence-level, not instruction-following, cannot emit structured JSON study aids, and were trained on Wikipedia/Newsela/lay-summary data whose references delete content (Devaraj et al.).
- Usable roles for the old checkpoints:
  - Baselines in an eval harness: KiS, `eilamc14/flan-t5-large-text-simplification`, `haining/scientific_abstract_simplification`.
  - A cheap non-LLM fallback for the "simplify sentence structure" step: `unikei/t5-base-split-and-rephrase`. Its OpenRAIL-M license allows commercial use with use-based restrictions; this needs a quick legal check.
- Lay-summary models such as `pszemraj/long-t5-tglobal-base-sci-simplify` are designed to compress and drop content. That is the wrong behaviour for NeuriRead's main rewrite, though they could serve as a draft "preview/overview" generator. The very high download count is likely automated or pipeline traffic rather than evidence of quality (not verifiable).
- The Simplify-This result (prompting copies inputs; fine-tuning restructures more) is a useful warning for distillation. A QLoRA student trained on API-teacher outputs should be checked both for under-simplification (copying) and for over-deletion.
- The Steady project is the closest public precedent for NeuriRead's planned architecture: small Gemma/Qwen QLoRA, LLM-labelled data with cross-model agreement filtering, and a JSON output that Python code validates for grounding. Its recipe (r16/alpha 32, 2 epochs, held-out-by-source split) is a reasonable template for Stage 4/5.

### Gaps
- No HF checkpoint was found that targets "simplify structure but preserve academic level and terminology". Every model found optimises toward lay or lower-grade output.
- Quality numbers are absent from most small fine-tune cards (Firefox BART, Cochrane Llama, easy-read LoRA), so their quality could not be verified.
- I did not find a 2024–2026 head-to-head of modern 3–8B open models fine-tuned for simplification vs. frontier API models on document-level educational text. TSAR 2025 is paragraph-level, CEFR-based and language-learner oriented.

## 2. Figurative language / idiom models and datasets (detection, explanation, literal paraphrase)

### Takeaway
Figurative-language detection is reasonably covered by small encoders: metaphor token taggers from HiTZ (Apache-2.0) and MAGPIE/PIE-based idiom taggers. Literal paraphrasing and explanation are thinly covered: a single 2022 T5 model with no license, a small 2021 parallel idiom→literal corpus with no license, a GPT-3.5-generated idiom-meaning KB, and FLUTE (figurative NLI with explanations). The best path is to use these resources as detection features and as seed/eval data, and let the LLM write the literal explanations.

### Cited Findings

**Models**
- `figurative-nlp/t5-figurative-paraphrase` "can convert the figurative/metaphorical expression to the literal expression". Example: "i will talk this story to you from A to Z" → "from beginning to end". It has no license tag, 2,469 all-time downloads and dates from 2022. The same org has `sarcasm-hyperbole-humor-paraphrase` and the reverse-direction `metaphor-idiom-simile-generation`. — [HF card](https://huggingface.co/figurative-nlp/t5-figurative-paraphrase); [HF org search](https://huggingface.co/models?search=figurative)
- `imranraad/idiom-xlm-roberta` is an idiom token-classification model trained on MAGPIE and EPIE. It is MIT-licensed with 19,768 all-time downloads, **but its card reports validation Precision/Recall/F1 = 0.000** (accuracy 0.996 is driven by the "O" tag). That suggests the published head detects nothing reliably. — [HF card](https://huggingface.co/imranraad/idiom-xlm-roberta)
- Metaphor detection token taggers:
  - `HiTZ/deberta-base-metaphor-detection-en` (Apache-2.0, 146 downloads in 30d, 2024-02), plus `HiTZ/deberta-large-…-en`, `HiTZ/xlm-roberta-large-metaphor-detection-en`, and Spanish and multilingual variants (2025-07). — [HF](https://huggingface.co/HiTZ/deberta-base-metaphor-detection-en)
  - `lwachowiak/Metaphor-Detection-XLMR` (CC-BY-NC-SA-3.0, 15 likes) — [HF](https://huggingface.co/lwachowiak/Metaphor-Detection-XLMR)
  - `CreativeLang/metaphor_detection_roberta_seq` (CC-BY-2.0) — [HF](https://huggingface.co/CreativeLang/metaphor_detection_roberta_seq)
- MelBERT (NAACL 2021 metaphor detection) has its official code on GitHub (54 stars, **no license file**) and **no official HF checkpoint**. The only hit is `EhsanAghazadeh/melbert-roberta`, a fill-mask upload with 25 downloads (30d). — [GitHub jin530/MelBERT](https://github.com/jin530/MelBERT); [HF search](https://huggingface.co/models?search=melbert)
- Recent idiom LLM fine-tunes are mostly non-English or tutoring-oriented, with low use. Examples: Bengali idiom "explanator" Llama-3.2 merges (2026-04, Apache-2.0) and `sdsdsddds/LFM2.5-1.2B-*-Idiomatizer-GGUF` (2026-11/12, an idiom *inserter* for language tutoring). — [HF search "idiom"](https://huggingface.co/models?search=idiom&sort=downloads)

**Datasets**
- **FLUTE** (`ColumbiaNLP/FLUTE`, AFL-3.0, 7,840 all-time): 9,000 figurative NLI instances **with natural-language explanations** across sarcasm, simile, metaphor and idioms. Built through a GPT-3 model-in-the-loop process with crowd workers and experts. — [HF](https://huggingface.co/datasets/ColumbiaNLP/FLUTE); [FLUTE paper arXiv 2205.12404](https://arxiv.org/abs/2205.12404)
- `ColumbiaNLP/V-FLUTE` is the visual variant (Apache-2.0, auto-gated). — [HF](https://huggingface.co/datasets/ColumbiaNLP/V-FLUTE)
- **Figurative RTE** (`tasksource/figurative-nli`, Chakrabarty et al., Findings ACL 2021): 10K–100K rows, no license tag. — [HF](https://huggingface.co/datasets/tasksource/figurative-nli)
- **Fig-QA** (`nightingal3/fig-qa`): MIT, 10K–100K rows, 30,513 all-time downloads. — [HF](https://huggingface.co/datasets/nightingal3/fig-qa)
- **MAGPIE**: a sense-annotated corpus of potentially idiomatic expressions, CC-BY-4.0 on GitHub (38 stars). — [GitHub hslh/magpie-corpus](https://github.com/hslh/magpie-corpus)
- `Gooogr/pie_idioms` (CC-BY-4.0) repackages 57,170 MAGPIE and PIE (BNC-based) instances as BIO-tagged token classification with an `is_pie` literal/idiomatic label. MAGPIE items are kept at confidence ≥0.75. — [HF](https://huggingface.co/datasets/Gooogr/pie_idioms)
- **PIE parallel corpus** (Zhou, Gong & Bhat, MWE 2021): 823 idiomatic expressions, with sentences containing them paired with the same sentences where the idiom is replaced by a **literal paraphrase**. It defines the tasks of idiomatic sentence generation and idiomatic sentence paraphrasing. Hosted on GitHub `zhjjn/MWE_PIE` (4 stars, **no license file**). — [ACL Anthology 2021.mwe-1.5](https://aclanthology.org/2021.mwe-1.5); [GitHub](https://github.com/zhjjn/MWE_PIE)
- **IdiomKB** (AAAI 2024): EN/ZH/JA idioms with figurative meanings that were **generated by gpt-3.5-turbo-0613** ("there may be errors"). GitHub has no license file. — [arXiv 2308.13961](https://arxiv.org/abs/2308.13961); [GitHub lishuang-w/IdiomKB](https://github.com/lishuang-w/IdiomKB)
- **IdiomX** (`aymansharara/IdiomX`, MIT, 2026-03, 4,317 all-time): 190K+ examples and 12K+ idioms in EN/AR/FR, labelled idiomatic/literal/borderline. Tasks are detection, context→idiom retrieval, AR→EN retrieval and **idiom interpretation**. It is an MSc project, so quality has not been independently checked. — [HF](https://huggingface.co/datasets/aymansharara/IdiomX)
- `SwashBuckler001/idiombench` (2026-11, license "other", manually gated) is new. — [HF](https://huggingface.co/datasets/SwashBuckler001/idiombench)
- Metaphor corpora from the CreativeLang org (CC-BY-2.0 tags):
  - `CreativeLang/vua20_metaphor` (VUA20, 100K–1M tokens/rows, 4,343 all-time) — [HF](https://huggingface.co/datasets/CreativeLang/vua20_metaphor)
  - `CreativeLang/moh_metaphor` and `CreativeLang/trofi_metaphor` — [HF moh](https://huggingface.co/datasets/CreativeLang/moh_metaphor); [HF trofi](https://huggingface.co/datasets/CreativeLang/trofi_metaphor)
  - `HiTZ/metaphor-llms` (Apache-2.0) — [HF search "metaphor"](https://huggingface.co/datasets?search=metaphor)
- Sarcasm corpora are numerous (for example `CreativeLang/SARC_Sarcasm` CC-BY-2.0 and `tasksource/figlang2020-sarcasm`). — [HF search "sarcasm"](https://huggingface.co/datasets?search=sarcasm)

### Inferences
- **Detection without LLM calls**: a HiTZ DeBERTa metaphor tagger (Apache-2.0) plus an idiom tagger fine-tuned in-house on `Gooogr/pie_idioms`/MAGPIE (CC-BY-4.0) would give a cheap Python pre-pass that flags candidate figurative spans for the LLM. `imranraad/idiom-xlm-roberta` should not be used without re-validation.
- **Explanation/paraphrase data**:
  - FLUTE explanations and PIE literal paraphrases are the closest training/eval resources for "explain figurative language literally".
  - PIE and IdiomKB have no license files, so they are safer as internal eval/seed lists than as redistributed training data.
  - IdiomKB's meanings are GPT-3.5 outputs and need spot checks.
- The literal-paraphrase T5 (no license, 2022) is outclassed by any modern instruct LLM. Treat it as a curiosity or baseline only.
- Textbook figurative language includes conventional academic metaphors ("the cell's powerhouse", "a market bubble"). None of the datasets above is drawn from textbooks, so an in-domain eval set will need to be built.

### Gaps
- No dataset of figurative/implicit language in **academic/textbook prose** with literal explanations was found.
- No HF dataset targets "make implicit meaning explicit" (implicature, unstated causal links) for neurodivergent readers. The closest are the IMPLI and figurative-NLI resources. I could not access IMPLI on HF; `Rachneet/impli` and `tasksource/impli` returned 401.
- No license was found for the PIE parallel corpus or IdiomKB data.

## 3. Simplification and readability datasets: licenses, size and fit for academic-level-preserving simplification

### Takeaway
The standard simplification datasets (ASSET, TurkCorpus, WikiAuto/WikiLarge, Newsela) are sentence-level Wikipedia/news corpora with share-alike or restrictive licenses. Their references routinely delete content, so they suit **evaluation of sentence restructuring** better than training a concept-preserving rewriter. The most domain-relevant open data is scientific/medical:
- Cochrane (CC-BY-4.0)
- PLOS/eLife lay summaries (CC-BY-4.0)
- Med-EASi, with elaboration/insertion annotations
- PLABA (750 abstracts)
- a new 2026 synthetic arXiv-abstract simplification set (CC-BY-4.0)

Readability corpora (OneStopEnglish CC-BY-SA, CLEAR CC BY-NC-SA, WeeBit by request) are useful for training or calibrating readability scorers, not rewriters.

### Cited Findings

**Core sentence-simplification benchmarks**
- **ASSET** (`facebook/asset`): CC-BY-SA-4.0, 1K–10K rows, 190,664 all-time downloads. It has multiple references per sentence covering several rewriting transformations. — [HF](https://huggingface.co/datasets/facebook/asset); [GitHub facebookresearch/asset](https://github.com/facebookresearch/asset)
- **GEM/wiki_auto_asset_turk**: license "other", 100K–1M rows, 46,286 all-time. It bundles WikiAuto training with the ASSET and TurkCorpus test sets. — [HF](https://huggingface.co/datasets/GEM/wiki_auto_asset_turk)
- **WikiAuto** (`chaojiang06/wiki_auto`): CC-BY-SA-3.0, 100K–1M rows. — [HF](https://huggingface.co/datasets/chaojiang06/wiki_auto)
- **TurkCorpus** originates from the `cocoxu/simplification` GitHub repo, which is GPL-3.0 (repo-level license; I did not confirm the data-specific terms). — [GitHub cocoxu/simplification](https://github.com/cocoxu/simplification)
- **WikiLarge** has several unofficial HF copies:
  - `eilamc14/wikilarge-clean` (CC-BY-SA-4.0, cleaned) — [HF](https://huggingface.co/datasets/eilamc14/wikilarge-clean)
  - `bogdancazan/wikilarge-text-simplification` (no license tag) — [HF](https://huggingface.co/datasets/bogdancazan/wikilarge-text-simplification)
  - `williamplacroix/graded_wikilarge` (MIT tag, 1M–10M rows, grade-labelled, with per-grade Alpaca-format splits) — [HF](https://huggingface.co/datasets/williamplacroix/graded_wikilarge)
- **Newsela** is not on HF. Access needs a request form and an NDA signed by both parties, and is currently granted only to "academically-affiliated researchers whose projects are likely to lead to a publication". — [Newsela data page](https://newsela.com/legal/data)
- **MultiSim** (`MichaelR207/MultiSim`): MIT tag, 1M–10M rows, sentence simplification across 12 languages (ACL 2023). — [HF](https://huggingface.co/datasets/MichaelR207/MultiSim); [GitHub (MIT)](https://github.com/XenonMolecule/MultiSim)
- **SWiPE** (document-level EW→SEW): 5,000 annotated document pairs and 40,000+ edits in 19 categories, including adding background information. The HF ID `Salesforce/SWiPE` returned 401 (gated, private or a different ID). — [SWiPE paper arXiv 2305.19204](https://arxiv.org/abs/2305.19204)
- **Elaborative simplification** (content addition and explanation generation): 1.3K instances, but drawn from Newsela, so Newsela terms apply. — [arXiv 2010.10035](https://arxiv.org/abs/2010.10035)
- **WikiSplit** (`google-research-datasets/wiki_split`): CC-BY-4.0, 100K–1M rows, for split-and-rephrase. — [HF](https://huggingface.co/datasets/google-research-datasets/wiki_split)

**Scientific / medical (closest to academic text)**
- **Cochrane** (`GEM/cochrane-simplification`): CC-BY-4.0, 15,058 all-time. — [HF](https://huggingface.co/datasets/GEM/cochrane-simplification)
- **CLEF SimpleText 2025 Task 1** used the Cochrane-auto corpus (abstracts and lay summaries realigned at sentence, paragraph and document levels) as training data. I did not find download or licence details for Cochrane-auto. — [CLEF 2025 SimpleText overview](https://dare.uva.nl/id/86a55025-0f74-4576-b902-9ebd7e888960); [Task 1 overview CEUR Vol-4038](https://ceur-ws.org/Vol-4038/paper_344.pdf)
- **PLABA**: 750 PubMed abstracts adapted to plain language (7,643 sentence pairs), targeting about a K8 education level, with download from OSF per the paper. I did not find a license statement. — [Attal et al., Scientific Data 2023](https://www.nature.com/articles/s41597-022-01920-3)
- **Med-EASi** (`cbasu/Med-EASi`): 1,979 expert→simple medical pairs spanning 4,478 UMLS concepts. Edits are annotated as **replacement, elaboration, insertion, deletion**, and UMLS concepts are listed per text. HF has no license tag; the companion GitHub repo CTRL-SIMP is MIT. — [HF](https://huggingface.co/datasets/cbasu/Med-EASi); [GitHub Chandrayee/CTRL-SIMP](https://github.com/Chandrayee/CTRL-SIMP)
- **Scientific lay summarisation** (PLOS/eLife): `tomasg25/scientific_lay_summarisation` (CC-BY-4.0, 16,443 all-time) and the normalised copies `pszemraj/scientific_lay_summarisation-plos-norm` and `-elife-norm` (MIT tag). `BioLaySumm/BioLaySumm2025-PLOS` and `-eLife` have no license tag. — [HF tomasg25](https://huggingface.co/datasets/tomasg25/scientific_lay_summarisation); [HF pszemraj PLOS](https://huggingface.co/datasets/pszemraj/scientific_lay_summarisation-plos-norm); [HF BioLaySumm2025-PLOS](https://huggingface.co/datasets/BioLaySumm/BioLaySumm2025-PLOS)
- **SciTLDR** (`allenai/scitldr`): HF license field "unknown", but the GitHub repo is Apache-2.0 (763 stars). Its target is extreme one-sentence summaries. — [HF](https://huggingface.co/datasets/allenai/scitldr); [GitHub](https://github.com/allenai/scitldr)
- **arXiv synthetic simplification set** (2026-10, CC-BY-4.0): `IoakeimE/text_simplification_arXiv_sft` holds 18,314 chosen LLM simplifications of arXiv abstracts with scores, from a thesis on "Training Language Models on Synthetic Data for Scientific Text Simplification". `_kto` and `_unfiltered` preference/raw versions are also available. — [HF](https://huggingface.co/datasets/IoakeimE/text_simplification_arXiv_sft)
- **Mismatched target audience**: `hasankursun/age-specific-text-simplification` (Apache-2.0, 17,177 examples) simplifies Wikipedia, news and arXiv texts **for ages 3–5**. — [HF](https://huggingface.co/datasets/hasankursun/age-specific-text-simplification)

**Educational readability corpora**
- **OneStopEnglish** (`iastate/onestop_english`): CC-BY-SA-4.0, 123,947 all-time. Articles at three reading levels (fewer than 1K rows on HF). — [HF](https://huggingface.co/datasets/iastate/onestop_english)
- **CLEAR corpus**: about 5,000 excerpts levelled for grades 3–12 with readability scores and metadata, under **CC BY-NC-SA 4.0** per the GitHub README. The HF copy `casey-martin/CommonLit-Ease-of-Readability` has no license tag or README. — [GitHub scrosseye/CLEAR-Corpus](https://github.com/scrosseye/CLEAR-Corpus); [HF copy](https://huggingface.co/datasets/casey-martin/CommonLit-Ease-of-Readability)
- **WeeBit**: only unofficial HF uploads were found, for example `deru35/only_weebit` (MIT tag, 25 downloads in 30d, provenance unclear). — [HF](https://huggingface.co/datasets/deru35/only_weebit)
- **Other readability data**: `agentlans/readability` (CC0, 100K–1M rows) — [HF](https://huggingface.co/datasets/agentlans/readability). The TSAR 2025 CEFR set has 100 paragraphs from pedagogical reading material — [TSAR 2025](https://aclanthology.org/2025.tsar-1.8).
- **Easy-to-Read English, 2025**: a dataset built mainly from parallel standard and Easy-to-Read English texts, annotated for why sentences are hard and which simplification strategies they need. Released on arXiv 2025-01; availability not confirmed. — [Khallaf et al., arXiv 2501.01796](https://arxiv.org/pdf/2501.01796)
- **Non-English easy-read / Leichte Sprache data**: `DEplain/DEplain-APA-sent` (German, license "other"), `UWV/Leesplank_NL_wikipedia_simplifications` (Dutch, CC-BY-NC-4.0, 1M–10M rows), `mirari/easy-read` (Spanish, 1,237 pairs from Plena inclusión, no license tag), and `jmelsbach/leichte-sprache-definitionen` (gated). — [HF DEplain](https://huggingface.co/datasets/DEplain/DEplain-APA-sent); [HF Leesplank](https://huggingface.co/datasets/UWV/Leesplank_NL_wikipedia_simplifications); [HF mirari/easy-read](https://huggingface.co/datasets/mirari/easy-read)

### Inferences
- **Evaluation vs. training**:
  - ASSET/TurkCorpus are best for a small regression test of the "simplify sentence structure" step, measured with SARI/LENS.
  - Med-EASi is uniquely valuable: its edit-type labels (elaboration/insertion vs. deletion) plus UMLS concept lists allow direct testing of **concept retention** and **legitimate elaboration vs. hallucination**. That matches NeuriRead's needs.
  - PLABA and Cochrane give long-form scientific source text.
- **Training data for the QLoRA student**: the most license-clean option is NeuriRead's own teacher-generated data (API model outputs on licensed or OER textbooks), filtered by the checkers in Section 5. Existing parallel corpora would teach deletion. CC-BY-SA sources (ASSET, WikiAuto, OneStopEnglish) carry share-alike obligations for derived datasets; NC sources (CLEAR, Leesplank, MUSS) and Newsela (NDA) should be kept out of any commercial training set.
- **Level mismatch**: most datasets target K8/lay/child readers. NeuriRead's level-preserving requirement means grade-level targets such as FKGL ≤ 8 are the wrong objective. The useful readability signal is the sentence-structure component (sentence length, clause depth), not vocabulary simplification of key terms.

### Gaps
- No public textbook-level (secondary/undergraduate) parallel corpus of "accessible but same-level" rewrites was found.
- No licenses were found for PLABA, Cochrane-auto (SimpleText 2025), BioLaySumm 2025, SWiPE on HF, or the TurkCorpus data specifically.
- WeeBit's official distribution terms were not verified; the HF copies are unofficial.

## 4. Autism / neurodivergent / dyslexia-specific models, datasets and projects

### Takeaway
Almost nothing on HF is both neurodivergent-specific and reading-side. Dyslexia items are mostly *writing* aids (spelling correction), tiny BART/Llama experiments, or empty datasets. Autism items are mostly chat/QA or screening tools, and there is one experimental "neurodivergent-aware tutor" QLoRA. Prior research on autism-oriented simplification predates LLMs (EasyRead, FIRST/Open Book). Easy-to-Read (E2R) work, mainly Spanish/German/Dutch, is the nearest standardised practice. NeuriRead would be one of very few projects in this space.

### Cited Findings

**HF models**
- `jburnford/dyslexic-writer-qwen3-{0.6b,1.7b,4b,14b}` (Apache-2.0, 2026-02/03) are Qwen3 fine-tunes for **spelling and grammar correction for dyslexic writers**. The 4B scores 85.6% exact match and 99.3% "no-error preservation", trained on ~495K synthetic examples; GGUF quantisations are available. 4B: 1,333 all-time downloads. — [HF card](https://huggingface.co/jburnford/dyslexic-writer-qwen3-4b)
- `kkierii/qwen3-tutor-safe-neurodivergent-smoltalk-stage2-gguf` (Apache-2.0, 2026-02, 250 all-time) is a Qwen3-8B QLoRA "patient tutor" for teens including autistic users. It was trained on `HuggingFaceTB/smoltalk` and `mattwesney/CoT_Neurodivergent_vs_Neurotypical_Interactions`, and the card explicitly calls it experimental, not clinically validated, with "no guarantee of accuracy". — [HF card](https://huggingface.co/kkierii/qwen3-tutor-safe-neurodivergent-smoltalk-stage2-gguf)
- Dyslexia simplifiers are small experiments:
  - `elvisbakunzi/dyslexia-friendly-text-simplifier` (bart-base, Apache-2.0, 720 all-time) — [HF](https://huggingface.co/elvisbakunzi/dyslexia-friendly-text-simplifier)
  - `3bdlhamed/llama-3-8b-dyslexia-simplification` (no license, 77 all-time; its training set `3bdlhamed/dyslexia-distilled-v1` has under 1K rows) — [HF](https://huggingface.co/3bdlhamed/llama-3-8b-dyslexia-simplification)
  - `suyog-ghimire/bart-dyslexia-*` (single-digit downloads) — [HF search "dyslexi"](https://huggingface.co/models?search=dyslexi)
- Autism-tagged LLMs (`Dhibe/autism-phi2-full`, `anand131516/autism-qwen3-1.7b`, `sivafullstackdeveloper/Llama-3.2-3B-autism-qa-lora`) are autism Q&A or conversation models, not text adaptation. Many "autism" hits are unrelated image-model names. — [HF search "autis"](https://huggingface.co/models?search=autis)

**HF datasets**
- `Neurodiverse/dyslexia-simplified-text-dataset` is MIT-tagged with an essentially **empty card** (24 bytes) and 262 all-time downloads. — [HF](https://huggingface.co/datasets/Neurodiverse/dyslexia-simplified-text-dataset)
- Other dyslexia datasets are handwriting, Sinhala writing errors, or synthetic dyslexic-typo injection (`gpric024/wmt14_injected_synthetic_dyslexia`, CC-BY-SA-4.0). — [HF search "dyslex"](https://huggingface.co/datasets?search=dyslex)
- Autism datasets on HF are genomics, screening, caregiver or chat data, not reading adaptation. — [HF search "autis"](https://huggingface.co/datasets?search=autis)

**Research (non-HF)**
- **EasyRead corpus**: Yaneva, Temnikova & Mitkov (LREC 2016) evaluated the readability of simplification output for readers with cognitive disabilities including autism, and introduced an EasyRead corpus of easy-to-read documents. — [ACL Anthology L16-1045](https://aclanthology.org/L16-1045/)
- **Autistic readers' needs**: Štajner, Evans & Dornescu (2014) checked whether manually simplified corpora conform to autistic readers' needs across 19 linguistic features — [W14-5606](https://aclanthology.org/W14-5606/). Evans, Orăsan & Dornescu (2014) evaluated syntactic simplification rules for people with autism — [W14-1215](https://aclanthology.org/W14-1215/).
- **Open Book** (FIRST project) is an assistive adaptive text-simplification tool tested in a cross-over multinational study with adolescents and adults with high-functioning autism (2019, pre-LLM). — [PMC6692437](https://pmc.ncbi.nlm.nih.gov/articles/PMC6692437)
- **Dyslexia-friendly summarisation** (Feb 2026): a GPT-4o iterative prompt-refinement pipeline on ~2,000 news articles, targeting Flesch Reading Ease ≥ 90. A composite readability+fidelity score ranged 0.13–0.73 (typical ~0.55), and the authors call for human evaluation with dyslexic readers. — [arXiv 2602.22524](https://arxiv.org/pdf/2602.22524)
- **Educational levelling** (Jan 2025): LLMs and prompting strategies levelled 60 informational passages from grade 12 down to grades 8/6/4, measuring grade-level accuracy, word-count change, and **keyword/key-phrase retention**. Both showed "variable utility" at grade 4. — [arXiv 2501.09158](https://arxiv.org/abs/2501.09158)
- **CLEARS shared task** (IberLEF 2025, Spanish Easy-to-Read adaptation): teams prompted LLaMA 3 and Gemma 3. The task framing cites E2R as supporting readers with dyslexia and autism spectrum conditions. — [CEUR CLEARS paper](https://ceur-ws.org/Vol-4098/CLEARS_paper2.pdf)

**GitHub projects (all low traction)**
- UNICEF Office of Innovation "EasyRead" is an LLM prototype that turns complex documents into Easy Read. It has moved to `officeofinnovation/easyread`; no license on the original repo. — [GitHub UNICEF-Ventures/easyRead](https://github.com/UNICEF-Ventures/easyRead)
- `valentinoulevey/easy-read` (MIT, French E2R): "The LLM rewrites, the code measures", the same LLM/Python split NeuriRead plans. — [GitHub](https://github.com/valentinoulevey/easy-read)
- `arjunaggarwaliit/ClarityLens` (MIT; adapts web content for ADHD, autism and dyslexia), `muhaalal/LexiAI` (MIT; dyslexia/ADHD, GPT-4 + OCR), `crowaltz24/bridger` (local-LLM browser extension for dyslexia/ADHD), and `Cogni-Libya/Bayan` (Arabic dyslexia simplification, with HF dataset `Congi-libya/bayan-simplification-corpus`, CC-BY-SA-4.0). All have ≤4 stars. — [GitHub search](https://github.com/search?q=dyslexia+text+simplification&type=repositories); [HF Bayan corpus](https://huggingface.co/datasets/Congi-libya/bayan-simplification-corpus)

### Inferences
- No existing HF model or dataset can be adopted for NeuriRead's neurodivergent-specific behaviours (literalising idioms, making implicit meaning explicit, ADHD-friendly chunking at the same academic level). These will have to come from NeuriRead's own prompt design, teacher-generated data and expert review.
- Pre-LLM autism-simplification literature (FIRST/Open Book, Štajner/Evans/Yaneva) gives evidence-based rules for prompt and checker design: which syntactic constructions and figurative or ambiguous items to target. The papers are on the ACL Anthology.
- The dyslexic-writer models could be an optional *writing-support* add-on (Apache-2.0, small, GGUF). They are out of scope for the reading-adaptation core.

### Gaps
- No public dataset of texts annotated for autistic readers' specific difficulties (idiom, metaphor, implicature, ambiguity) with literal rewrites was found on HF. The Yaneva/FIRST corpora's availability and licenses were not verified.
- I found no 2024–2026 peer-reviewed user study measuring LLM-adapted academic text with autistic or ADHD students.
- I did not search ACM ASSETS/CHI proceedings in depth; there may be HCI studies not indexed by these searches.

## 5. Evaluation tools usable as automatic checkers (dropped concepts, hallucinated additions, simplicity, readability)

### Takeaway
A layered checker is best, since no single metric works alone:
1. **Hallucinated additions**: sentence-level grounding checkers, scoring each output sentence against the source. Options are MiniCheck-Flan-T5-Large (MIT), HHEM-2.1-Open (Apache-2.0, unlimited context, CPU-friendly) and AlignScore (MIT).
2. **Dropped concepts**: the same checkers run in reverse (source claims vs. output), plus deterministic key-term retention.
3. **Overall meaning preservation**: MeaningBERT v2-large.
4. **Simplicity/readability**: SLE, LENS-SALSA (reference-free, with word-level error tags), DeBERTa readability regressors, and textstat.
5. **Regression tests against references**: SARI/BERTScore/LENS.

Simplification-specific research shows that classic metrics (SARI, BLEU, FKGL) miss both omissions and insertions.

### Cited Findings

**Simplification-specific metrics**
- **LENS** (ACL 2023) is a learned, **reference-based** simplification metric trained on the SimpEval human judgements, with higher correlation to humans than earlier metrics. Install with `pip install lens-metric`; checkpoint `davidheineman/lens` is Apache-2.0 on HF. The GitHub repo has no license file. — [LENS paper arXiv 2212.09739](https://arxiv.org/abs/2212.09739v1); [HF card](https://huggingface.co/davidheineman/lens); [GitHub Yao-Dou/LENS](https://github.com/yao-dou/lens)
- **LENS-SALSA** (`davidheineman/lens-salsa`, Apache-2.0) is **reference-free**. It takes (complex, simple) pairs and returns a 0–100 score **plus word-level edit/error tagging** via `recover_output()`. SALSA's 19K edit annotations on 840 simplifications showed GPT-3.5 makes more quality edits than humans but "still exhibits frequent errors". — [HF card](https://huggingface.co/davidheineman/lens-salsa); [SALSA arXiv 2305.14458](https://arxiv.org/abs/2305.14458)
- **SLE** (`liamcripwell/sle-base`, MIT, roberta-base regression, 14,943 all-time) is a learned, **reference-less** simplicity estimate. `sle_delta` compares output with input, and simplicity is deliberately separated from fluency and meaning preservation. — [HF card](https://huggingface.co/liamcripwell/sle-base); [SLE arXiv 2310.08170](https://arxiv.org/abs/2310.08170); [GitHub (MIT)](https://github.com/liamcripwell/sle)
- **MeaningBERT** (`davebulaval/MeaningBERT`, MIT, 6,293,147 all-time) scores meaning preservation between sentences. The v2 `large` subfolder (DeBERTa-v3-large) reaches Pearson r = 0.704 vs. 0.323 for v1 on 1,536 human-annotated pairs, with per-corpus r of 0.867 (SimpEval), 0.393 (SimpleText) and **0.069 (PLABA)**. That is weak on biomedical/scientific plain-language pairs. — [HF card](https://huggingface.co/davebulaval/MeaningBERT)
- **EASSE** (SARI, FKGL, etc.) is **GPL-3.0** on GitHub (168 stars, last push 2023). — [GitHub feralvam/easse](https://github.com/feralvam/easse)
- **BERTScore** is MIT (1,922 stars). — [GitHub Tiiiger/bert_score](https://github.com/Tiiiger/bert_score)
- **textstat** is MIT (1,395 stars, actively maintained; last push 2026-10). — [GitHub textstat/textstat](https://github.com/textstat/textstat)
- **Limits of classic metrics**: they do not capture unsupported insertions and key-information omissions in simplification — [arXiv 2204.07562](https://arxiv.org/abs/2204.07562). They also have difficulty assessing LLM simplifications — [arXiv 2403.04963](https://arxiv.org/pdf/2403.04963). TSAR 2025 reports automatic metrics saturating — [TSAR 2025](https://aclanthology.org/2025.tsar-1.8).

**Factual-consistency / grounding checkers (catching hallucinated additions; also omissions when run in reverse)**
- **MiniCheck** (EMNLP 2024) trains small fact-checkers on GPT-4-generated synthetic data that reach "GPT-4-level performance but for 400x lower cost" on LLM-AggreFact (11 human-annotated grounding datasets). The model takes (document, **single sentence**), so multi-sentence outputs must be split first. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774); [GitHub Liyan06/MiniCheck (Apache-2.0)](https://github.com/Liyan06/MiniCheck)
  - Checkpoints: `lytang/MiniCheck-Flan-T5-Large` (0.8B, MIT, 503,101 all-time, 27,868 in 30d); `lytang/MiniCheck-RoBERTa-Large` and `lytang/MiniCheck-DeBERTa-v3-Large` (0.4B, MIT). — [HF FT5](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large)
  - `bespokelabs/Bespoke-MiniCheck-7B` (7.7B) is described as SOTA on LLM-AggreFact, but it is **CC BY-NC 4.0** (commercial licence on request). — [HF card](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B)
- **HHEM-2.1-Open** (`vectara/hallucination_evaluation_model`): Apache-2.0, Flan-T5-base backbone (~110M), 7,299,342 all-time and 89,620 in 30d. It has "unlimited context length", uses under 600 MB RAM at fp32 and takes ~1.5 s for a 2k-token input on a modern x86 CPU. It returns a 0–1 consistency score with per-sentence scores in the demo. Detection is explicitly asymmetric (premise→hypothesis). — [HF card](https://huggingface.co/vectara/hallucination_evaluation_model)
- **AlignScore** (ACL 2023): a unified information-alignment function for factual consistency across tasks and input lengths. Checkpoint `yzha/AlignScore` and code are MIT (179 stars). — [arXiv 2305.16739](https://arxiv.org/abs/2305.16739); [GitHub yuh-zha/AlignScore](https://github.com/yuh-zha/AlignScore); [HF](https://huggingface.co/yzha/AlignScore)
- **SummaC** (NLI-based consistency, TACL) has Apache-2.0 code (109 stars, last push 2025-01). — [GitHub tingofurro/summac](https://github.com/tingofurro/summac)
- **General NLI cross-encoders** for custom entailment checks (all high-usage):
  - `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (MIT, 435M, 5.58M all-time) — [HF](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)
  - `cross-encoder/nli-deberta-v3-base` (Apache-2.0, 184M, 6.89M all-time) — [HF](https://huggingface.co/cross-encoder/nli-deberta-v3-base)
  - `MoritzLaurer/ModernBERT-large-zeroshot-v2.0` (Apache-2.0, 396M, 2024-12; longer context) — [HF](https://huggingface.co/MoritzLaurer/ModernBERT-large-zeroshot-v2.0)
  - `FacebookAI/roberta-large-mnli` (MIT) — [HF](https://huggingface.co/FacebookAI/roberta-large-mnli)
  - `microsoft/deberta-xlarge-mnli` (MIT) — [HF](https://huggingface.co/microsoft/deberta-xlarge-mnli)
  - `tals/albert-xlarge-vitaminc-mnli` (12.4M all-time, no license tag) — [HF](https://huggingface.co/tals/albert-xlarge-vitaminc-mnli)
- `Unbabel/wmt22-cometkiwi-da` (a reference-free quality estimator sometimes reused for rewriting) is **CC-BY-NC-SA-4.0**. — [HF](https://huggingface.co/Unbabel/wmt22-cometkiwi-da)
- `lucadiliello/BLEURT-20` (HF port, no license tag). — [HF](https://huggingface.co/lucadiliello/BLEURT-20)

**Readability estimators (learned)**
- `agentlans/deberta-v3-base-readability-v2` (Apache-2.0, 184M) regresses US grade level. It has RMSE 0.50 on a 20% held-out split of 105K paragraphs and 16,977 all-time downloads; an xsmall variant (RMSE 0.63) is available. — [HF card](https://huggingface.co/agentlans/deberta-v3-base-readability-v2)
- `opendatalab/meta-rater-readability-rating` (MIT) — [HF](https://huggingface.co/opendatalab/meta-rater-readability-rating)

### Inferences
- **Recommended checker stack** for NeuriRead's "nothing dropped, nothing invented" rule:
  - **(a) Additions**: split the adapted text into sentences and score each against the source chunk with MiniCheck-FT5 or HHEM-2.1-Open. Flag low-support sentences.
  - **(b) Omissions**: reverse the direction. Split the *source* into sentences or atomic claims and check each against the adapted text as the premise. A source claim that is not entailed by the output is a candidate dropped concept.
  - **(c) Key terms**: deterministic glossary/term-retention check. Extract terms with GLiNER/KBIR/KeyBERT (Section 6), lemmatise, and require every key term to appear in the output.
  - **(d) Overall**: MeaningBERT v2-large meaning score, with thresholds calibrated on NeuriRead's own data (it is weak on PLABA-style scientific pairs).
  - **(e) Simplicity**: SLE delta, LENS-SALSA and textstat sentence-length/syllable statistics to confirm the structure actually got simpler.
- **Explanations look like hallucinations.** NeuriRead *intentionally adds* literal explanations of idioms and makes implicit meaning explicit, so entailment checkers will flag these as unsupported. Mitigation: have the LLM emit added explanations in a separate JSON field, or wrap them in tags, so Python checks them separately (for example against a glossary or the LLM's own cited source span) and excludes them from the addition check. Med-EASi's elaboration/insertion labels can be used to test that the checker separates legitimate elaboration from hallucination.
- **Best for each failure mode**, from the evidence gathered:
  - Hallucinated additions: MiniCheck (strongest documented small-model grounding performance, MIT) and HHEM-2.1 (Apache-2.0, long context, CPU-cheap).
  - Dropped concepts: reverse-direction entailment plus deterministic term matching. No off-the-shelf model is designed specifically for omission detection in simplification.
- **Licence cautions**: avoid Bespoke-MiniCheck-7B (NC) and COMETKiwi (NC) in a commercial pipeline. EASSE is GPL-3.0, so call it as a separate tool, or reimplement SARI rather than linking it into proprietary code.

### Gaps
- I found no published head-to-head of MiniCheck vs. HHEM vs. AlignScore specifically on **simplification omission/insertion** errors. Their benchmark numbers come from summarisation/RAG grounding (LLM-AggreFact), so NeuriRead will need its own small annotated calibration set.
- Exact LLM-AggreFact balanced-accuracy numbers per model were not extracted (the leaderboard is at llm-aggrefact.github.io).
- LENS's GitHub repo has no license file even though the HF card says Apache-2.0; this needs confirmation before commercial use.

## 6. Small encoder models for the Python pipeline (term extraction, NER, idiom/metaphor detection, readability) that avoid LLM calls

### Takeaway
There are mature, permissively licensed, heavily used small models for the deterministic Python layer:
- **GLiNER** (Apache-2.0, zero-shot span extraction with custom labels such as "scientific term" or "process"), for term and glossary extraction
- **KBIR keyphrase tagger** (MIT) and **KeyBERT** (MIT)
- **SciBERT** as an embedding backbone for scientific text
- **HiTZ DeBERTa metaphor taggers** (Apache-2.0)
- a **MAGPIE/PIE idiom tagger** (better trained in-house than taken from HF)
- **DeBERTa readability regressors** (Apache-2.0)
- **split-and-rephrase T5** for deterministic sentence splitting

### Cited Findings
- **GLiNER** extracts arbitrary entity types zero-shot:
  - `urchade/gliner_multi-v2.1` (Apache-2.0, 289M, 1,025,412 all-time) — [HF](https://huggingface.co/urchade/gliner_multi-v2.1)
  - `urchade/gliner_large-v2.1` (Apache-2.0, 369,080 all-time) — [HF](https://huggingface.co/urchade/gliner_large-v2.1)
  - `knowledgator/gliner-multitask-large-v0.5` (Apache-2.0, 142 likes) — [HF](https://huggingface.co/knowledgator/gliner-multitask-large-v0.5)
  - Library: Apache-2.0, 4,338 stars, active (last push 2026-11). — [GitHub urchade/GLiNER](https://github.com/urchade/GLiNER)
- **Keyphrase extraction**: `ml6team/keyphrase-extraction-kbir-inspec` (MIT, token classification, 1,895,185 all-time, 122,072 in 30d) — [HF](https://huggingface.co/ml6team/keyphrase-extraction-kbir-inspec). **KeyBERT** (MIT, 4,228 stars, last push 2026-11) — [GitHub MaartenGr/KeyBERT](https://github.com/MaartenGr/KeyBERT).
- **SciBERT** (`allenai/scibert_scivocab_uncased`, 47.6M all-time; no license tag on the HF API) is a common scientific-text encoder backbone. — [HF](https://huggingface.co/allenai/scibert_scivocab_uncased)
- **Idiom/metaphor detectors**: see Section 2. HiTZ metaphor taggers are Apache-2.0. `imranraad/idiom-xlm-roberta` reports F1 = 0.000 on its card. `Gooogr/pie_idioms` (CC-BY-4.0, BIO-tagged, 57K instances) is ready-made data for training an idiom tagger. — [HF HiTZ](https://huggingface.co/HiTZ/deberta-base-metaphor-detection-en); [HF imranraad](https://huggingface.co/imranraad/idiom-xlm-roberta); [HF pie_idioms](https://huggingface.co/datasets/Gooogr/pie_idioms)
- **Readability/simplicity**: `agentlans/deberta-v3-base-readability-v2` (Apache-2.0) and `liamcripwell/sle-base` (MIT); textstat for formula-based metrics. — [HF agentlans](https://huggingface.co/agentlans/deberta-v3-base-readability-v2); [HF SLE](https://huggingface.co/liamcripwell/sle-base); [GitHub textstat](https://github.com/textstat/textstat)
- **Sentence splitting**: `unikei/t5-base-split-and-rephrase` (OpenRAIL-M, 1.47M all-time), plus WikiSplit (CC-BY-4.0) for training. — [HF model](https://huggingface.co/unikei/t5-base-split-and-rephrase); [HF WikiSplit](https://huggingface.co/datasets/google-research-datasets/wiki_split)
- **Zero-shot classification** (for example tagging sentences as "definition", "example", "procedure step" to drive study-aid templates): `facebook/bart-large-mnli` (MIT, 170M all-time downloads) — [HF](https://huggingface.co/facebook/bart-large-mnli). `MoritzLaurer/ModernBERT-large-zeroshot-v2.0` (Apache-2.0) — [HF](https://huggingface.co/MoritzLaurer/ModernBERT-large-zeroshot-v2.0).

### Inferences
- **A concrete Python pre/post layer**:
  1. GLiNER with labels such as ["technical term", "scientific concept", "named law/theory", "unit/quantity", "process"], plus KBIR keyphrases, gives the "must-survive" key-term list and glossary candidates before any LLM call.
  2. The HiTZ metaphor tagger and an in-house PIE/MAGPIE idiom tagger flag figurative spans for the LLM to literalise.
  3. After generation, run term-retention matching, MiniCheck/HHEM bidirectional checks and the readability delta (Section 5).

  All of these run on CPU or a small GPU with permissive licenses.
- GLiNER's generic labels may under-extract domain jargon in specialised textbooks. A small fine-tune on teacher-LLM-labelled glossary terms (which NeuriRead's own pipeline will produce) is a plausible Stage 3–4 improvement.

### Gaps
- I found no HF model trained specifically to extract **textbook glossary / key-term** spans, or a benchmark for it. The closest are generic keyphrase (Inspec) and zero-shot NER models.
- No small encoder for **implicit-meaning / implicature detection** in expository text was found.
- SciBERT's license is not stated on the HF API record; its license terms were not verified in this session.
