# Research evidence on LLMs for neurodivergent-accessible text rewriting, and how to evaluate model choice

Scope note: research done 2026-12-06. Most sources were read from the arXiv abstract page, ACL Anthology PDF, or full HTML, as marked. Where only a search-engine snippet was available, the finding is flagged "(snippet only)". Model versions are given wherever the source names them. Many 2024 papers test models (GPT-4-0613, GPT-3.5, Llama-3) that have since been replaced.

---

## Q1. Which published studies (2023–2026) compare LLMs on text simplification, plain-language summarisation or readability control? What were the results and failure modes?

### Takeaway
Across the 2024–2025 benchmarks, the frontier models (GPT-5/4.1/4o, Gemini 2.5, Claude Sonnet 4, Qwen2.5-72B) keep meaning better than small models, and the gap is largest in meaning preservation. Fluency and "simplicity" are close to saturated even for 3B models. The main failure modes are meaning change at the word level (paraphrase errors), omissions and brevity/completeness trade-offs, occasional confident hallucinations, and trouble handling technical terms. Getting reliable control over the reading level usually needed multiple LLMs, several iterations, and a judge or re-ranking step.

### Cited Findings
**TSAR 2025 shared task (EMNLP 2025 workshop; read from full PDF)**
- The task was to simplify English pedagogical paragraphs to CEFR A2 or B1. The data was 100 British Council source texts, each with 200 teacher-written references. There were 48 submissions from 20 teams, and 34 distinct LLMs were used (23 open, 11 commercial). — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8/)
- Official scoring combined three things: CEFR compliance as the RMSE of a fine-tuned ModernBERT CEFR classifier (weight 0.5), MeaningBERT against the source (0.167), and MeaningBERT against the reference (0.333). The organisers considered BERTScore but dropped it, because they judged it to capture surface overlap rather than true semantic preservation. — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)
- The winning system, EhiMeNLP run1, scored RMSE 0.000, MeaningBERT(src) 0.902 and MeaningBERT(ref) 0.845. It was an ensemble of six LLMs (GPT-5, GPT-4.1, o3, GPT-OSS-20B, Qwen3-32B, Llama-3.3-70B) generating up to 120 candidates per input. Second was UoL-UPF (RMSE 0.000, MB 0.856/0.857), which used Minimum Bayes Risk plus CEFR-labeller re-ranking over multiple models and prompts. — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)
- Single-model runs scored as follows. Claude-Sonnet-4 (Archaeology team): RMSE 0.122, MB 0.779/0.804, rank 6.01. Llama-3.1-8B (Archaeology): RMSE 0.265, MB 0.782/0.789, rank 7.64. Llama-3.2-1B: RMSE 0.212, MB 0.706/0.731, rank 11.10, which is noticeably worse on meaning. The best submission using only open-weights models was taskGen with prompted Llama-3.1-8B (rank 7.48). — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)
- The organisers concluded that among single-LLM systems, commercial models such as GPT-5 or Gemini 2.5 did "substantially better" than open-weights Llama or Gemma. All top-5 submissions used at least four LLM variants. On average, prompting strategies ranked 7.70, agentic ones 8.48 and rule-based ones 13.00. LLM-as-judge loops (6.33) ranked slightly better than loops using the CEFR labeller (6.70). — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)
- The organisers' conclusions were that dependable control "often relies on complex, iterative generation strategies", that current systems "are approaching the limits of existing automatic evaluation metrics", and that the ensemble winners carry "substantial computational and financial costs". — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)
- Several teams independently reported a trade-off between hitting the target level and preserving meaning. Examples are STARLING (Gemma-3-27B) and OneNRC (models under 20B), which found that small models can do some readability control but trade off CEFR accuracy against meaning. — [OneNRC](https://aclanthology.org/2025.tsar-1.9/); [STARLING](https://aclanthology.org/2025.tsar-1.12.pdf) (snippet only for STARLING)
- In OUNLP's experiments, one-pass simplification did poorly and multi-round simplification steadily moved more sentences to the target level. — [OUNLP](https://arxiv.org/html/2511.04495) (snippet only)

**Wu & Arase, error-based human evaluation (arXiv 2403.04963; v1 Mar 2024 tested GPT-4-0613; v3 May 2025 added Qwen2.5-72B and Llama-3.2-3B; later in ACM TALLIP)**
- The paper uses 7 error types: Lack of Simplicity (lexical and structural), Altered Meaning (lexical and structural), Coreference, Repetition and Hallucination. — [Wu & Arase v3](https://arxiv.org/html/2403.04963v3)
- Total errors excluding the SimPA dataset: Control-T5 (fine-tuned) 350, Llama-3.2-3B 326, GPT-4 211, Qwen2.5-72B 172. Qwen2.5-72B made fewer errors than GPT-4. — [Wu & Arase v3](https://arxiv.org/html/2403.04963v3)
- The most common LLM error was Lack of Simplicity–Lexical (GPT-4 144, Qwen 98), followed by Altered Meaning–Lexical (GPT-4 94, Qwen 59). GPT-4 "struggles with lexical paraphrasing". Llama-3.2-3B produced repetition and hallucination more often than the other models. — [Wu & Arase v3](https://arxiv.org/html/2403.04963v3)
- Meaning-preservation Likert scores (1–3) on Newsela: GPT-4 2.66, Qwen 2.62, Llama-3.2-3B 1.78, Control-T5 1.16. Simplicity and fluency ratings were similar across models. — [Wu & Arase v3](https://arxiv.org/html/2403.04963v3)

**TREC PLABA 2023–2024, biomedical plain-language adaptation (Ondov et al., J. Biomed. Inform.; arXiv 2507.14096 v2, Jul 2025)**
- In 2023 the best system on human evaluation was a zero-shot, sentence-by-sentence text-davinci-003 baseline. Its round-2 final score was 94.58, against 94.88 for human references. Its completeness (98.72) and accuracy (97.65) were higher than the human references (96.16 and 96.21), but human references were simpler (93.56 vs 91.51). — [PLABA lessons](https://arxiv.org/html/2507.14096v2)
- Fine-tuned systems had higher SARI (PLABA_4 44.12 vs 35.90 for the zero-shot LLM), yet were rated worse by humans. — [PLABA lessons](https://arxiv.org/html/2507.14096v2)
- In 2024, the runs included GPT-4o, GPT-4o-mini, Gemini 1.5 Pro, Llama-3.1 and Mistral variants. Accuracy was about 88–98, but brevity ranged from 37.82 to 87.55, and completeness and brevity were negatively correlated. "Large, convincing hallucinations" still appeared even with sentence-level generation. Systems struggled to identify difficult terms and decide how to replace them (best identification F1 0.5255, best classification macro-F1 0.3931). — [PLABA lessons](https://arxiv.org/html/2507.14096v2); [PLABA 2024 overview](https://pages.nist.gov/trec-browser/trec33/plaba/overview)

**CLEF SimpleText 2025 (Springer LNCS overview)**
- The 2025 edition added a biomedical corpus, Cochrane-auto (aligned Cochrane abstracts and plain-language summaries). It also ran a dedicated task on detecting, classifying and avoiding hallucinations ("spurious information"). 74 teams registered. — [CLEF 2025 SimpleText overview](https://link.springer.com/chapter/10.1007/978-3-032-04354-2_23) (abstract only; detailed results tables not read)
- The University of Amsterdam team compared fine-tuning BART with jargon-aware prompting of Llama 3.1. — [UvA at SimpleText 2025](https://ceur-ws.org/Vol-4038/paper_359.pdf) (snippet only)

**Targeted concept simplification (Asthana, Rashkin, Clark, Huot, Lapata; EMNLP 2024)**
- The authors built the WikiDomains dataset (about 22k definitions across 13 academic domains, each with one difficult concept). Human judges preferred an explanation of the difficult concept to a simplification that replaced the concept phrase. No single model was best on both ease of understanding and meaning preservation. Automatic metrics correlated with human judgements at only about 0.2. — [Asthana et al. 2024](https://arxiv.org/abs/2410.20763)

**Effect on real readers (Guidroz et al., arXiv 2505.01980, May 2025)**
- This was a randomised study with 4,563 participants and 31 texts in six domains, using an unnamed LLM with "self-refinement" for "minimally lossy" simplification. Readers of the simplified text scored 3.9 points higher (absolute) on multiple-choice comprehension. The gain by domain was PubMed +14.6%, finance +5.5%, aerospace/CS +3.8% and law +3.5%. Perceived ease rose by 0.33 on a 5-point NASA-TLX-style scale. — [Guidroz et al. 2025](https://arxiv.org/abs/2505.01980)

**Simplification erases secondary meanings (Ellinger, Anschütz, Groh; RANLP 2025)**
- The paper tested DeepSeek-V3, Llama 4 Maverick, Qwen3-30B-A3B, GPT-4o-mini and Llama 3.1 8B. Asking for "Simple" or "ELI5" definitions "drastically degrades definition completeness by neglecting polysemy", meaning the definitions drop key senses. DPO fine-tuning of Llama 3.1 8B substantially improved this. — [Ellinger et al. 2025](https://arxiv.org/abs/2507.11981)

### Inferences
- For NeuriRead's no-lowering requirement, the most relevant failure modes are lexical meaning change (the most common error even for GPT-4), dropped or mis-replaced technical terms (PLABA term-handling scores are low), and loss of secondary meanings when asked to "simplify". These all fit the planned Python checks for term retention and fidelity, and they argue for explicitly instructing the model to keep the term and add an explanation rather than substitute it. Asthana et al. found that readers prefer explanation over substitution.
- Simplifying one sentence at a time with the source sentence in context (the PLABA design) gave high completeness and accuracy. It did not remove hallucinations, so a per-sentence NLI or entailment check is still needed.
- TSAR shows that generating several candidates and re-ranking them with a meaning check improves results more than switching models does. NeuriRead's "retry ×2 then fall back" loop could become "generate N, score, pick best" at little extra cost for sentence-level calls.
- In 2024–2025 human evaluations, Qwen2.5-72B made as few errors as GPT-4 or fewer. This makes large open-weights Qwen-class models plausible teachers for the distillation stage, which suits the stated preference for an open-weights teacher.

### Gaps
- I found no head-to-head human evaluation of the newest models (GPT-5.x, Claude 4.x, Gemini 2.5/3) specifically on academic textbook simplification. In TSAR, Claude-Sonnet-4 appears only as a single-model run, and the newer models appear mostly inside ensembles.
- I did not read the full CLEF SimpleText 2025 results tables (hallucination detection scores, per-model results). I did not search for SimpleText 2026 outcomes.
- I did not locate the per-team BEA 2024–2025 workshop papers on simplification.

---

## Q2. Studies specifically on LLMs for autistic, dyslexic, ADHD or easy-to-read audiences, including human evaluations with neurodivergent participants. What did those readers prefer?

### Takeaway
Direct evidence is thin. I found no peer-reviewed study in which autistic readers judged LLM-simplified academic text. The closest work comes from HCI: an LLM texting aid for autistic users (8 participants), audits showing that LLMs stereotype once autism is disclosed, dyslexia work that argues for fidelity-preserving changes to presentation rather than content, and community analyses. The consistent message is: be explicit rather than vague, don't patronise, don't delete content, allow customisation, and don't rely on a "write for an autistic reader" persona prompt.

### Cited Findings
- **TwIPS (Haroon & Dogar; arXiv July 2024, ASSETS '24 per a citing source).** This LLM texting app interprets the tone and meaning of incoming messages, checks the tone of outgoing ones, and suggests rephrasings. In an in-lab study with 8 autistic participants, they found it easy to ask for clarification and saw it as a better alternative to tone indicators. The authors flag user autonomy vs AI mediation, appropriate trust in AI, and the need for customisation as design tensions. — [TwIPS](https://arxiv.org/abs/2407.17760)
- **CHI '26, "Are we writing an advice column for Spock here?" (Wohn, Çarık, Ding, Lee, Kim, Rho).** The authors audited 345,000 responses from six LLMs across 12 autism stereotypes and interviewed 11 autistic participants. When autism was disclosed, the LLMs disproportionately advised avoiding social events, confrontation, new experiences and romance. Participants were split: some found this affirming, others found it "infantilizing or undermining opportunities for growth." — [Wohn et al. 2026](https://arxiv.org/abs/2601.12690)
- **NDBench (Gupta & Buryi, arXiv April 2026).** Two unnamed frontier models, four neurodivergent profiles and 576 outputs. Saying in the system prompt that the user is neurodivergent changed output mostly in structure (more headings, more step detail; p<10⁻⁸). Only explicit adjustment instructions reduced "masking-reinforcement", by 36–44%. Only 2 of 6 harm dimensions reached inter-judge α ≥ 0.67. — [Gupta & Buryi 2026](https://arxiv.org/abs/2605.00113)
- **Carik, Ping, Ding, Rho (arXiv Oct 2024; ACM publication).** A qualitative analysis of 61 neurodivergent Reddit communities. It found 20 LLM use cases. Key complaints were "overly neurotypical" responses and the limits of text-only interaction, and users shared prompts to make output more neurodivergent-friendly. — [Carik et al.](https://arxiv.org/abs/2410.06336). A search snippet of the ACM version adds that ADHD users' discussions were 52% about prompting frustration and that dyslexic users found text-centric interaction most challenging (72.73%). — [ACM version](https://dl.acm.org/doi/pdf/10.1145/3701194) (snippet only, not verified)
- **Autistic perspectives on AI for negative self-talk (arXiv 2503.17504).** Practitioners noted that LLM responses often rely on "vague and abstract language", and more than half of participants wanted interaction beyond text. — [arXiv 2503.17504](https://arxiv.org/pdf/2503.17504) (snippet only)
- **Pre-LLM autism reading evidence.** In eye-tracking work by Yaneva et al., cited in a 25-year review of reading-support HCI, readers with ASD relied more on images and visual cues, rated text difficulty very differently from one another, and rated Plain English texts as more appropriate. — [ASSETS 2025 review](https://dl.acm.org/doi/full/10.1145/3663547.3746355) (snippet only). Earlier work argued that simplifying similes and comparisons would help autistic readers. — [Niculae & Yaneva 2013](https://aclanthology.org/P13-3013.pdf)
- **Figurative language in autism (2025 scoping review).** Autistic people are described as interpreting language overly literally. — [Scoping review, Behav. Sci. 2025](https://doi.org/10.3390/bs15111556). A 2025 study of autistic children found slower responses to metaphors and also to literal control items, which suggests the difficulty is not specific to figurative language. — (snippet only, via the same search; [Springer JADD 2025](https://link.springer.com/article/10.1007/s10803-025-06838-4))
- **Dyslexia, DFT-GEN (Yu et al., arXiv July 2026).** The paper argues that generic simplification "can delete terminology, task constraints, or source evidence that readers still need". It uses protected spans for terms and constraints plus a deterministic controller for visual layout (chunk length, spacing, highlighting budget). It won 93% of English and 64% of Chinese pairwise comparisons for visual accessibility against same-backbone controls. A pilot with dyslexic adults showed reduced effort while questions stayed answerable (no participant count in the abstract). — [DFT-GEN](https://arxiv.org/abs/2608.13583)
- **Dyslexia, LARF (CHI EA '25).** 150 dyslexic participants preferred AI-annotated text (an annotation approach, not rewriting). — [search result, arXiv 2504.00941](https://arxiv.org/pdf/2504.00941) (snippet only)
- **Easy-to-read, CLEARS 2025 (IberLEF; Spanish plain language and easy-to-read).** CardiffNLP prompted LLaMA 3 and Gemma 3 for readers with cognitive, intellectual or learning disabilities, including dyslexia, ADHD and aphasia. This was a prompting study, not a user study. — [CardiffNLP at CLEARS-2025](https://arxiv.org/pdf/2508.03240)
- **Intellectual disability.** Säuberli et al. (CHI '24) assessed the comprehensibility of simplified texts with people with intellectual disabilities. A related line of work fine-tunes simplification models on these readers' preference pairs. — [Säuberli et al. 2024](https://arxiv.org/pdf/2402.13094) (snippet only; preference-tuning detail not verified)

### Inferences
- Don't put "the reader is autistic" in prompts as the control signal. NDBench shows that persona assertion mostly changes structure, and the CHI '26 audit shows that disclosure triggers stereotyped, patronising behaviour. Name the transformations explicitly instead ("explain idiom X literally", "state the implied causal link"). This also keeps the JSON tasks neutral about the reader profile, which matches the architecture where Python renders per profile.
- The DFT-GEN design (protected spans plus deterministic rendering, with the LLM not doing layout) is close to NeuriRead's split. It is a useful 2026 citation for not letting the LLM make presentation decisions.
- Readers' preferences differ widely (Yaneva: autistic readers rated difficulty very differently; TwIPS: customisation needed). This supports the "combinable presets, not diagnosis buckets" approach and argues for testing with real students rather than relying on proxies.

### Gaps
- I found no study, 2023–2026, in which autistic students or adults rated LLM-simplified or LLM-annotated academic or educational text. This is the biggest evidence gap for NeuriRead, and the planned student pilot would be novel evidence.
- I found no ADHD-specific user study of LLM text adaptation, only community analysis and shared tasks that name ADHD among target groups.
- TwIPS does not name its LLM, and the abstract does not report accuracy of interpretations or cases of over-explanation.

---

## Q3. LLM figurative language and idiom understanding, and explanation quality by model size

### Takeaway
Larger models are generally better at figurative language. The effect of size is weaker for idioms than for similes, and chain-of-thought helps idioms more. Results vary by task: a small model (Phi-4-mini) came out best at idiom paraphrasing in one 2026 benchmark. Small models are consistently weaker at keeping the intended figurative sense, and LLM judges score idiom explanations reliably only when given the reference meaning.

### Cited Findings
- **Multilingual idioms and similes (COLING 2025).** "In nearly all cases" larger models were more accurate on both simile and idiom tasks, but the gain was smaller for idioms. Among open models, Qwen2-72B was best on idioms, ahead even of the closed models tested. Chain-of-thought mattered more for idioms than for similes. — [COLING 2025](https://aclanthology.org/2025.coling-main.580.pdf); [arXiv 2410.16461](https://arxiv.org/html/2410.16461) (snippet only)
- **MIDAS (Kim et al., EMNLP 2025).** Idioms with meanings in six languages. LLMs use a hybrid of memorisation and context-based reasoning, especially for compositional idioms. — [Kim et al. 2025](https://arxiv.org/abs/2505.16216) (abstract only; per-model numbers not read)
- **Bangla idioms (arXiv 2609.03410, 2026).** Phi-4-mini-instruct was best at paraphrasing, Kimi-K2 at span detection and Gemini-2.5-flash at meaning identification. The best model depended on the subtask rather than size. — [arXiv 2609.03410](https://arxiv.org/pdf/2609.03410) (snippet only)
- **Moroccan Darija figurative language (arXiv 2610.25406, 2026).** GPT-4.1 kept the intended figurative sense in most examples, a small model was weakest, and human and LLM judges agreed on the relative ranking of systems. — [arXiv 2610.25406](https://arxiv.org/pdf/2610.25406) (snippet only)
- **Judging idiom explanations.** One study used GPT-4.1 as judge but had Claude-3.5-Sonnet judge the GPT outputs to avoid self-preference bias. Another found that GPT-4o's agreement with human annotators improved when it was given the idiom's meaning. — [search result set incl. arXiv 2510.23828](https://arxiv.org/pdf/2510.23828) (snippet only; which paper said which was not confirmed)
- **Older baseline.** On Fig-QA, the best model (GPT-3 davinci) scored 68.41% zero-shot against 94.42% for humans. — [Liu et al. 2022](https://ar5iv.labs.arxiv.org/html/2204.12632). Small vs large models on MiQA ranged from chance to human-level. — [MiQA](https://arxiv.org/html/2210.07993.pdf)
- **Metaphor identification (arXiv 2509.24866).** Fine-tuned GPT-4.1-mini reached median F1 0.79 and was the best fine-tuned model. — [arXiv 2509.24866](https://arxiv.org/html/2509.24866v1) (snippet only)

### Inferences
- Explaining idioms and metaphors is likely the task where a 3–8B student most needs distillation and checking, especially for culturally specific or creative metaphors common in humanities textbooks. One option is a hybrid: Python or a lexicon finds candidate idioms, and the small model explains them with the dictionary meaning supplied. The large model handles novel metaphors.
- Detecting figurative language (span detection) and explaining it are different abilities with different leaders. The harness should score them separately.
- For judging idiom explanations, supply a reference meaning (from a lexicon or teacher output) and use a judge from a different model family.

### Gaps
- I found no benchmark that scores generated literal explanations of idioms or metaphors for autistic readers (for example, whether the explanation is fully literal or brings in new figurative language). This would need to be built in-house.
- I did not obtain per-model numbers for 7–8B open models on English idiom explanation.

---

## Q4. Distillation and small fine-tuned models vs large prompted models for simplification

### Takeaway
Small models (1–8B), prompted or fine-tuned, are competitive on fluency and simplicity but clearly worse on meaning preservation, and they hallucinate or repeat more. Distilling synthetic data from a large model works: German4All produced a SOTA model in German, and DPO fixed a 3B/8B weakness. However, distillation can increase harmful simplifications even while automatic scores rise, so the training data must be filtered and the student needs its own safety checks.

### Cited Findings
- **TSAR 2025.** Prompted Llama-3.1-8B (taskGen) ranked 7.48 and was the best open-weights-only submission. A 1B Llama lost noticeably on meaning (MeaningBERT 0.706/0.731 vs about 0.85 for the leaders). Fine-tuned-LLM approaches were a minority (4 of 48 submissions). The organisers also asked whether LLM-generated CEFR data should supplement expert data, warning that synthetic data used "without careful validation checks risks producing noisy approximations" and calling for filtering and expert validation. — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)
- **OneNRC (TSAR 2025).** Small models under 20B "are capable of doing some readability controlled text simplification", with a trade-off between level accuracy and meaning. The team criticised the shared task's reliance on automatic metrics with "ad-hoc weighting". — [OneNRC](https://aclanthology.org/2025.tsar-1.9/)
- **Hayakawa, Bott, Saggion (arXiv Sept 2025), "Towards Trustworthy Lexical Simplification: Exploring Safety and Efficiency with Small LLMs".** Across 5 languages, distillation with synthesized data raised automatic metric scores, but manual analysis found it also increased harmful simplifications. The model's own output probability was a useful signal for flagging harmful outputs, and a filter built on it suppressed them while keeping most beneficial ones. — [Hayakawa et al. 2025](https://arxiv.org/abs/2509.25086)
- **German4All (Anschütz et al., INLG 2025).** Over 25,000 paragraph-level paraphrases at five readability levels were synthesized with GPT-4 and checked by human and LLM judges. An open model fine-tuned on this data reached SOTA German simplification (base model and size not on the abstract page). — [German4All](https://arxiv.org/abs/2508.17973)
- **DPO for small models (RANLP 2025).** DPO on Llama 3.1 8B "substantially improves" completeness of homonym definitions under simplification prompts. — [Ellinger et al. 2025](https://arxiv.org/abs/2507.11981)
- **Wu & Arase v3.** Llama-3.2-3B had more repetition and hallucination than GPT-4 or Qwen2.5-72B, and much lower meaning preservation on Newsela (1.78 vs 2.66). The fine-tuned Control-T5 had the most Altered-Meaning and Coreference errors. — [Wu & Arase v3](https://arxiv.org/html/2403.04963v3)
- **PLABA 2023.** Fine-tuned systems scored higher on SARI but lower in human evaluation than a zero-shot LLM, so SARI cannot be used to choose between a student and a teacher. — [PLABA lessons](https://arxiv.org/html/2507.14096v2)

### Inferences
- The staged plan (teacher distillation, then fidelity filtering plus human review, then QLoRA 3–8B) is consistent with the evidence. The evidence says to add three things: (a) a safety filter on the student at inference time, such as token log-probability or entailment confidence, routing low-confidence cases to the large model, as Hayakawa et al. did; (b) a preference-tuning step (DPO on pairs where the student dropped a term or meaning against a corrected output), since SFT alone may not fix completeness; (c) evaluating the student on human-rated meaning preservation, not SARI.
- Use separate sentence-level and section-level routing. 3–8B models look adequate for sentence restructuring with terms protected, and weakest on meaning-heavy explanations (implicit meaning, novel metaphors). This supports the planned hybrid routing.
- Distillation with candidate selection (several teacher outputs, keep the best by fidelity score) reflects what won TSAR. It likely produces cleaner training data than one teacher sample per input.

### Gaps
- I found no published head-to-head study in which a QLoRA 3–8B student distilled from a frontier teacher is compared with that teacher under human evaluation for English educational simplification. The closest are German4All and Hayakawa et al., and neither gave student-vs-teacher numbers on the abstract page.
- I did not verify the specific small-model sizes or teacher model in Hayakawa et al. (full PDF not read).
- I did not search for BEA-workshop distillation papers specifically.

---

## Q5. Structured output reliability: JSON schema adherence benchmarks, and whether constrained decoding hurts quality

### Takeaway
Constrained decoding (grammar or JSON-schema enforcement) makes output structurally valid, even for very small models, and does not hurt, and slightly helps, short-answer task accuracy in JSONSchemaBench. Strict JSON formats can hurt reasoning-heavy generation, though, and schema validity does not guarantee correct content. For NeuriRead, use constrained decoding for the JSON envelope, keep fields that need reasoning in natural language, order keys so reasoning comes before conclusions, and validate the content separately.

### Cited Findings
- **JSONSchemaBench (Geng et al., EPFL and Microsoft; arXiv Jan–Feb 2025; ICML 2025).** About 10K real-world schemas in 10 datasets plus the official JSON Schema Test Suite. It compares Guidance, Outlines, llama.cpp, XGrammar, OpenAI and Gemini structured output on efficiency, coverage and quality. The best framework supports about twice as many schemas as the worst. Constrained decoding can speed generation up by about 50% and "consistently improves downstream task performance by up to 4%", including on GSM8K. Guidance came out best overall. — [JSONSchemaBench](https://arxiv.org/abs/2501.10868); [ICML 2025](https://icml.cc/virtual/2025/51849)
- **"Let Me Speak Freely?" (Tam et al., EMNLP 2024 Industry).** Format restrictions caused "a significant decline in LLMs' reasoning abilities", and stricter formats (JSON mode) degraded reasoning most. Classification tasks improved under strict formats. Mitigations: key order matters (reasoning before answer), and an "NL-to-Format" two-step approach nearly matched unconstrained quality. Models tested: GPT-3.5-turbo, Gemini 1.5 Flash, Llama-3-8B-Instruct, Gemma-2-9B-Instruct. — [Tam et al. 2024](https://aclanthology.org/2024.emnlp-industry.91)
- **Chavan (arXiv Sept 2026), "Constrained Decoding Eliminates Structural Failures in Small LLMs but Reveals a Scale-Dependent Semantic Gap".** Five open models from 0.6B to 4B, 14 tasks, comparing native, Outlines and XGrammar decoding. Schema validity rose from 78.6–92.9% to 100%. Type-coercion errors were fixed, but instruction-semantic failures were not, and the gap depends on scale. "CD's reach ends exactly where schema conformance ends." — [Chavan 2026](https://arxiv.org/abs/2609.23742)
- **StructEval (Waterloo TIGER-Lab; TMLR 01/2026, ICLR 2026 poster).** 18–21 formats (JSON, YAML, CSV, HTML, React, SVG). The best model (o1-mini) averaged only 75.58, open models were about 10 points behind, and generation was harder than conversion. — [StructEval](https://arxiv.org/abs/2505.20139)

### Inferences
- For the POC on a frontier API, use the provider's native strict JSON-schema mode. For the vLLM-served student, use XGrammar or Outlines guided decoding (both supported by vLLM). Either way, structural failures should drop to about zero, and the retry budget is then spent only on fidelity failures.
- Schema design matters. Put fields that need reasoning (e.g., "implicit_meaning_rationale") before the final rewritten sentence, or split into an NL-reasoning call followed by a format step if quality drops. Keep enums and IDs strict, and avoid many nested optional fields (schema coverage varies by framework).
- The eval harness should report "valid JSON rate" and "semantically correct field rate" separately, since the 2026 small-model study shows they diverge.

### Gaps
- I found no study measuring the effect of constrained decoding on simplification or rewriting quality specifically (as opposed to reasoning, classification or extraction).
- Practitioners have publicly disputed the "Let Me Speak Freely" findings, attributing the drops to prompt or parsing artefacts. I did not retrieve or verify that rebuttal in this session.
- I did not read per-model JSON scores from StructEval or the per-provider compliance rates from JSONSchemaBench.

---

## Q6. Recommended evaluation methodology, and what a model-selection eval harness for this product should contain

### Takeaway
Standard simplification metrics are no longer adequate for choosing between strong LLMs. SARI, BLEU and FKGL track human judgement poorly, BERTScore and LENS only partly, and TSAR says metrics are "saturating". Use a layered harness: deterministic checks (schema, term and concept retention, numbers and entities), meaning checks against the source (MeaningBERT or NLI, both directions), a calibrated cross-family LLM judge scoring one criterion at a time with references supplied, and a small but real human evaluation with target readers, including comprehension tests.

### Cited Findings
**Automatic metrics**
- In PLABA, BLEU and ROUGE correlated poorly with human judgements of simplicity and accuracy. SARI and SAMSA correlated worst, even with four references. BERTScore did much better. — [PLABA lessons](https://arxiv.org/html/2507.14096v2)
- In Wu & Arase, LENS (−0.16) and BERTScore (−0.12) barely detected whether an error was present. For meaning, BERTScore correlated 0.37 against 0.11 for LENS. For simplicity, LENS correlated 0.43 against 0.06 for BERTScore. For GPT-4 and Qwen outputs specifically, quality correlations were weak (BERTScore 0.20–0.33, LENS 0.01–0.03): the metrics "lack sufficient sensitivity" for high-quality LLM output. — [Wu & Arase v3](https://arxiv.org/html/2403.04963v3)
- TSAR 2025 used MeaningBERT (trained on human meaning-preservation ratings) instead of BERTScore. It used a fine-tuned ModernBERT CEFR classifier for level, with RMSE to penalise distance from the target level. — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)
- For concept-level simplification, automatic metrics correlated with humans at about 0.2. — [Asthana et al. 2024](https://arxiv.org/abs/2410.20763)

**LLM-as-judge**
- In DETECT (German simplification, arXiv Oct 2025), LLM judges agreed with humans best on meaning preservation (r = 0.77; v1 reported 0.68) and worst on simplicity (r = 0.28). LLM judges blurred criteria together (simplicity–meaning correlation 0.82 vs 0.25 for humans), and different LLM judges agreed with each other less than human raters did. — [DETECT](https://arxiv.org/html/2510.22212v1) (snippet only)
- A TSAR 2025 workshop paper found LLM-as-judge about as reliable as traditional metrics for CEFR simplification. — [TSAR 2025 paper 14](https://aclanthology.org/2025.tsar-1.14.pdf) (snippet only)
- In German4All, the LLM judge tracked human trends but was stricter about information loss at lower complexity levels. — [German4All](https://arxiv.org/abs/2508.17973) (snippet only)
- A 2025 study argued that a panel ("jury") of LLM judges is often consistent enough for simplification evaluation. — [arXiv 2504.09394](https://arxiv.org/html/2504.09394) (snippet only)
- Bias controls: use a judge from a different model family (e.g., Claude judging GPT outputs) to avoid self-preference, and supply reference meanings for idioms. — [figurative-language judge studies](https://arxiv.org/pdf/2510.23828) (snippet only)
- NDBench found that only 2 of 6 harm dimensions reached inter-judge α ≥ 0.67, so judge reliability must be checked for each dimension. — [Gupta & Buryi 2026](https://arxiv.org/abs/2605.00113)

**Human evaluation**
- Wu & Arase argue for outcome-based error annotation (7 error types) as a middle ground between shallow Likert ratings and overly detailed linguistic annotation, so that non-linguists can annotate. — [Wu & Arase](https://ar5iv.labs.arxiv.org/html/2403.04963)
- PLABA's 2024 human rubric covered simplicity, accuracy, completeness and brevity, with fluency dropped because 98% of outputs were fluent. Its term-level tasks (identify difficult term, classify replacement type) had low scores. — [PLABA lessons](https://arxiv.org/html/2507.14096v2)
- Guidroz et al. measured actual benefit through randomised comprehension MCQs (original vs simplified), with and without the text available, plus a NASA-TLX-style load measure. — [Guidroz et al. 2025](https://arxiv.org/abs/2505.01980)
- The TSAR organisers say the question is now whether outputs are good enough for real learners, not whether models can simplify, and they call for expert-in-the-loop pedagogical validation. — [TSAR 2025 Findings](https://aclanthology.org/2025.tsar-1.8.pdf)

### Inferences
These are recommendations synthesised from the findings above; they were not tested by any single source. Proposed model-selection harness for NeuriRead:

1. **Gold set.** About 150–300 sentences and 15–30 sections drawn from 3–5 textbook domains (STEM, humanities, social science), stratified to include idioms and metaphors, implicit causal or contrastive links, long multi-clause sentences, dense terminology, numbers and units, and negation and hedging. For each item, write by hand the required key terms and concepts, the literal meaning of each figurative expression, and the implicit facts that must be made explicit. Hold out 20–30% that is never used for prompt tuning, and keep it separate from any distillation training data.
2. **Layer A, deterministic checks (Python, per output).** JSON schema validity (expected 100% with constrained decoding), sentence-ID integrity, key-term retention (exact or lemma match against the protected-term list), preservation of numbers, units, named entities and negation, and length-ratio bounds. These gate everything else, and the primary score is the pass rate.
3. **Layer B, meaning checks against the source.** MeaningBERT and bidirectional NLI entailment (source entails output, so nothing is added; output entails source facts, so nothing is lost), scored per sentence. Report the hallucination rate (unentailed content) and omission rate separately, since PLABA and SimpleText show both happen. Treat BERTScore as a weak secondary signal only.
4. **Layer C, task-specific LLM judge.** A judge from a different model family from the candidate, given one criterion per prompt (DETECT shows judges blur criteria): (a) the idiom explanation is literal and correct given the reference meaning; (b) the implicit meaning made explicit is supported by the source; (c) the output is not patronising and does not lower the academic level; (d) study-aid accuracy. Calibrate it on about 100 human-labelled items and use it only for the criteria where agreement is acceptable (for example κ or α ≥ 0.6–0.67, as NDBench used).
5. **Layer D, readability and structure.** Sentence length, clause count and FKGL as descriptive measures, not targets. Optionally use a readability classifier like TSAR's CEFR model. Don't reward simplicity on its own, because the product forbids lowering the level.
6. **Layer E, human evaluation.** (a) Expert rubric: Wu & Arase's 7 error types plus completeness, term handling and "academic level preserved", with 2+ annotators. (b) A small pilot with neurodivergent students (autistic, ADHD, dyslexic, recruited with appropriate consent and ethics), using within-subject comprehension MCQs and perceived load as in Guidroz et al., plus preference and patronising-tone ratings. Because preferences vary widely, analyse per participant, not only on average.
7. **Selection metrics.** For each candidate model, configuration and prompt: Layer A and B pass rates, judge scores, cost and latency per section, and retry and fallback rate. For the distilled student, also measure the confidence-filter routing rate (the fraction sent to the large model), as in Hayakawa et al. Run each configuration 3+ times because of sampling variance, and report confidence intervals.
8. **Candidates.** Based on the 2024–2025 evidence: frontier API models (current GPT, Claude and Gemini tiers) for the POC and judge roles, Qwen-class 30–235B and Llama-3.3-70B as open teacher candidates (Qwen2.5-72B made as few errors as GPT-4 or fewer), and Qwen3 or Llama-3.x 3–8B as student bases. Treat 1–3B as too lossy for meaning-heavy tasks without routing (Llama-3.2-1B/3B results in TSAR and Wu & Arase).

### Gaps
- I found no validated, published metric for "kept the academic level while increasing accessibility". It would have to be defined in-house (term and concept retention plus expert rating).
- I found no published inter-rater reliability for neurodivergent readers judging simplified text. Pilot sizes and statistical power for such studies are not established in the literature found.
- NLI or entailment checks (e.g., AlignScore, SummaC) for simplification hallucination detection were not specifically benchmarked in the sources read. The recommendation to use them is inferred from the hallucination findings in PLABA and SimpleText, not taken from a head-to-head study.
