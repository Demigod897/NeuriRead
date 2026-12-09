# Requirements: Neurodivergent Textbook Adaptation (MVP)

## Introduction

This system adapts academic text (textbook chapters, lecture notes, papers) for readers who are autistic, have ADHD, or are dyslexic, **without lowering the academic level**. Every concept and technical term in the source must survive the adaptation. Adaptation adds explanation and structure; it does not remove content.

The system splits work into two kinds:

- **Language work, done by an LLM through an API:** explaining figurative language, making implicit meaning explicit, writing study aids (section preview, key points, glossary, step-by-step versions) and simplifying sentences. The LLM returns **structured JSON only**, never formatted text.
- **Everything else, done by deterministic Python code:** parsing uploads, splitting text, extracting key terms, validating LLM output, caching, and rendering the adapted content to match each reader's display preferences.

A section is adapted by the LLM **once**. Every reader profile and display change is produced by re-rendering the stored result, with no further LLM calls.

Autism is the primary target for the MVP because its needs are mostly language-level (literal language, explicit meaning, predictable structure), which is where an LLM adds value that existing reading tools do not provide.

### Glossary

| Term | Meaning |
|---|---|
| Source document | The file a user uploads. |
| Section | A heading-delimited part of the source document, the unit of LLM adaptation. |
| Block | A structural element within a section: paragraph, list, heading, equation, table or figure. |
| Key term | A technical term or concept extracted from a section that must be preserved. |
| Adaptation | The stored JSON the LLM produced for one section, after validation. |
| Profile | A reader's set of needs toggles and display settings. |
| Preset | A named starting profile (Autism, ADHD, Dyslexia) that the reader can then change. |
| Placeholder | A token such as `[EQ3]` that stands in for content the LLM must not change. |

### Out of scope for the MVP

- Training or fine-tuning a model (planned later, using data this system collects).
- User accounts, payments and multi-tenant hosting.
- OCR of scanned PDFs that have no text layer.
- A publisher review portal (the data model supports it; the UI is later).
- Native mobile apps.
- Translating between languages.

---

## Requirement 1: Upload and parse documents

**User story:** As a student or teacher, I want to upload a textbook chapter in a common format, so that I can get an adapted version without retyping it.

### Acceptance criteria

1. WHEN a user uploads a PDF, DOCX or EPUB file up to 50 MB, THE SYSTEM SHALL parse it into an ordered list of sections, each containing ordered blocks.
2. THE SYSTEM SHALL preserve the heading hierarchy of the source document as section headings and levels.
3. THE SYSTEM SHALL preserve equations as LaTeX, and tables and figures as pass-through blocks, without sending their content to the LLM for rewriting.
4. IF the uploaded file has an unsupported format or exceeds the size limit, THEN THE SYSTEM SHALL reject it with a message naming the reason.
5. IF a PDF has no extractable text layer, THEN THE SYSTEM SHALL reject it with a message saying that scanned PDFs are not supported yet.
6. WHEN parsing completes, THE SYSTEM SHALL show the user the document title, the number of sections and an estimated adaptation cost before any LLM call is made.

## Requirement 2: Prepare text for adaptation

**User story:** As the system, I need the text split into stable, identifiable units, so that LLM output can be aligned to the source and checked.

### Acceptance criteria

1. THE SYSTEM SHALL split each paragraph and list item into sentences and give each sentence a stable ID (for example `s-3-2-14`: section 3.2, sentence 14).
2. THE SYSTEM SHALL replace inline math, citations and numbered references inside sentences with placeholders before sending them to the LLM, and SHALL restore them after.
3. THE SYSTEM SHALL extract a list of key terms for each section using deterministic NLP (noun phrases, term frequency, bold or italic source formatting where available).
4. WHEN a section exceeds the configured token budget for one LLM call, THE SYSTEM SHALL split it into batches on paragraph boundaries.

## Requirement 3: Reader profiles and presets

**User story:** As a reader, I want to start from a preset for my condition and then turn individual features on or off, so that the adaptation fits me rather than a label.

### Acceptance criteria

1. THE SYSTEM SHALL offer three presets: Autism, ADHD and Dyslexia.
2. THE SYSTEM SHALL let the reader combine presets (for example Autism + ADHD), applying the union of their enabled features.
3. THE SYSTEM SHALL let the reader turn every individual feature on or off after choosing a preset.
4. THE SYSTEM SHALL save the reader's profile in the browser and reapply it on the next visit.
5. WHEN the reader changes any profile setting, THE SYSTEM SHALL update the display without making an LLM call.

## Requirement 4: Explain figurative language and implicit meaning (LLM)

**User story:** As an autistic reader, I want metaphors, idioms and implied meaning spelled out, so that I understand what the author literally means.

### Acceptance criteria

1. FOR each sentence, THE SYSTEM SHALL ask the LLM to identify figurative phrases (metaphors, idioms, figures of speech) and return each with a literal equivalent.
2. FOR each sentence, THE SYSTEM SHALL ask the LLM to return the implicit meaning (an unstated cause, consequence, assumption or intention) when one exists, and null otherwise.
3. THE SYSTEM SHALL require every figurative phrase returned to occur verbatim in the source sentence, and SHALL discard any that do not.
4. WHEN the Autism preset is on, THE SYSTEM SHALL show literal equivalents and implicit meanings inline by default.

## Requirement 5: Study aids (LLM)

**User story:** As a reader with ADHD or autism, I want to know what a section covers before I read it and what mattered after, so that the text feels predictable and I can keep my focus.

### Acceptance criteria

1. FOR each section, THE SYSTEM SHALL ask the LLM for: a preview (at most 2 sentences on what the section covers), key points (3 to 7 items), a glossary of the section's key terms, and a step-by-step version when the section describes a process (null otherwise).
2. THE SYSTEM SHALL require the glossary to include every key term extracted in Requirement 2.3 that appears in the section.
3. THE SYSTEM SHALL require glossary definitions to be accurate to the source subject, and SHALL NOT allow a definition that contradicts how the source uses the term.

## Requirement 6: Sentence simplification (LLM)

**User story:** As a reader, I want long, complex sentences rewritten in plain language, so that I spend effort on the ideas rather than the grammar.

### Acceptance criteria

1. FOR each sentence, THE SYSTEM SHALL ask the LLM for a simplified version that keeps every key term, number, placeholder and claim of the original.
2. THE SYSTEM SHALL allow a simplified version to be split into several shorter sentences.
3. THE SYSTEM SHALL NOT allow a simplified version to replace a key term with a non-technical synonym; it may add a plain explanation next to the term.
4. WHEN a sentence is already plain (as judged by the LLM), THE SYSTEM SHALL accept the original sentence unchanged as the simplified version.

## Requirement 7: Structured output contract

**User story:** As a developer, I want the LLM to return data in a fixed schema behind one module, so that output is testable and the provider can be changed.

### Acceptance criteria

1. THE SYSTEM SHALL request LLM output as JSON matching a versioned schema, using the provider's structured-output feature where available.
2. THE SYSTEM SHALL NOT accept HTML, Markdown formatting or styling instructions from the LLM.
3. THE SYSTEM SHALL route all LLM calls through a single client interface, so that a provider can be swapped by adding one adapter and changing configuration.
4. THE SYSTEM SHALL store prompts as versioned files, and SHALL record the prompt version and model name with every adaptation.

## Requirement 8: Fidelity validation

**User story:** As a reader and as a teacher, I want proof that the adapted text says the same thing as the original, so that I can trust it for study and exams.

### Acceptance criteria

1. WHEN the LLM returns output, THE SYSTEM SHALL validate it against the schema.
2. THE SYSTEM SHALL check that every input sentence ID appears exactly once in the output.
3. THE SYSTEM SHALL check that every key term of the section appears in the simplified text of the section.
4. THE SYSTEM SHALL check that every number and placeholder in each source sentence appears in its simplified version.
5. THE SYSTEM SHALL check that the simplified text of the section is not harder to read than the original, measured by a readability score with a configurable tolerance, for sections over 100 words.
6. THE SYSTEM SHALL check that no simplified sentence is shorter than 30% of its source sentence's length, to catch dropped content.
7. IF any check fails, THEN THE SYSTEM SHALL retry the LLM call up to 2 times, including the failed checks in the retry request.
8. IF a section still fails after the retries, THEN THE SYSTEM SHALL mark it as flagged, show the original text for the failing sentences, and tell the reader that this part was not adapted.
9. THE SYSTEM SHALL store the validation result (passed, errors, number of attempts) with every adaptation.

## Requirement 9: Adapt once, render many

**User story:** As the operator, I want each section adapted only once, so that LLM cost does not grow with the number of readers or setting changes.

### Acceptance criteria

1. THE SYSTEM SHALL compute every LLM-produced field for a section in the adaptation, regardless of which profile requested it.
2. THE SYSTEM SHALL cache adaptations by a key made of the section text hash, prompt version, schema version and model name.
3. WHEN an adaptation with a matching cache key exists, THE SYSTEM SHALL reuse it without an LLM call.
4. THE SYSTEM SHALL NOT make an LLM call during rendering.

## Requirement 10: Rendering and display settings (Python)

**User story:** As a reader, I want the text displayed in the way that suits how I read, so that reading is less tiring.

### Acceptance criteria

1. THE SYSTEM SHALL render adaptations to HTML from templates, applying the reader's profile.
2. THE SYSTEM SHALL support these display settings: font family (including at least one font designed for legibility), font size, letter spacing, word spacing, line height, maximum line length, background tint and left alignment with no justification.
3. THE SYSTEM SHALL support a chunked view that shows a configurable number of sentences or paragraphs at a time, with a visible progress indicator.
4. THE SYSTEM SHALL support a focus mode that dims everything except the current paragraph.
5. THE SYSTEM SHALL support a reading ruler that highlights the current line.
6. THE SYSTEM SHALL support a low-sensory theme with muted colours and no animation.
7. THE SYSTEM SHALL place the preview at the start of each section and the key points at its end, and SHALL show the glossary in a panel the reader can open or close.
8. THE SYSTEM SHALL render step-by-step versions as numbered lists.
9. WHEN rendering from a cached adaptation, THE SYSTEM SHALL return the page in under 300 ms for a section of up to 2,000 words.

## Requirement 11: Original and adapted views

**User story:** As a reader, I want to see the original text whenever I choose, so that I can check the adaptation and learn the original wording used in exams.

### Acceptance criteria

1. THE SYSTEM SHALL provide a toggle on every paragraph to switch between the adapted and the original text.
2. THE SYSTEM SHALL provide a global toggle to switch the whole document between adapted and original.
3. THE SYSTEM SHALL visibly mark any sentence shown in its original form because it failed validation.

## Requirement 12: Text-to-speech

**User story:** As a dyslexic reader, I want the text read aloud with the current sentence highlighted, so that I can follow along by listening.

### Acceptance criteria

1. THE SYSTEM SHALL read the displayed text (adapted or original) aloud using the browser's speech synthesis.
2. WHILE reading aloud, THE SYSTEM SHALL highlight the sentence being spoken.
3. THE SYSTEM SHALL let the reader play, pause, skip by sentence and change the speech rate.

## Requirement 13: Privacy and content handling

**User story:** As a user uploading copyrighted or personal material, I want my files handled carefully, so that I stay in control of them.

### Acceptance criteria

1. THE SYSTEM SHALL store uploaded files and adaptations only in local storage controlled by the operator.
2. THE SYSTEM SHALL let a user delete a document, which removes the file, its sections and its adaptations.
3. THE SYSTEM SHALL NOT use uploaded content or adaptations as training data unless the uploader has explicitly opted in.
4. THE SYSTEM SHALL read LLM API keys from environment variables and SHALL NOT log them.
5. THE SYSTEM SHALL send the LLM only the text needed for the current section, never the whole file.

## Requirement 14: Cost and observability

**User story:** As the operator, I want to see what each adaptation cost and why it failed, so that I can control spend and fix prompts.

### Acceptance criteria

1. THE SYSTEM SHALL log, for every LLM call: document ID, section ID, model, prompt version, input and output tokens, latency, attempt number and validation result.
2. THE SYSTEM SHALL estimate the cost of adapting a document before adaptation starts (Requirement 1.6) and report the actual cost after.
3. THE SYSTEM SHALL show adaptation progress per document (sections done, flagged and remaining).

## Requirement 15: Evaluation

**User story:** As the team, I want a repeatable way to measure adaptation quality, so that prompt or model changes can be compared before release.

### Acceptance criteria

1. THE SYSTEM SHALL include an evaluation set of at least 20 textbook sections across at least 4 subjects, with expected key terms.
2. THE SYSTEM SHALL provide a command that runs the pipeline on the evaluation set and reports: validation pass rate, retry rate, key-term preservation, readability change, token cost and flagged sections.
3. THE SYSTEM SHALL save evaluation reports with the prompt version and model, so that runs can be compared.
4. THE SYSTEM SHALL export adaptations with a reviewer rubric (accuracy, completeness, literalness, clarity) for human review by subject experts and autistic readers.

---

## Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | The reader UI SHALL meet WCAG 2.2 AA. |
| NFR-2 | A 30-page chapter SHALL finish adapting within 10 minutes with default concurrency. |
| NFR-3 | The pipeline SHALL be resumable: a crash mid-document SHALL NOT repeat sections already adapted. |
| NFR-4 | All LLM-dependent tests SHALL run offline against a fake provider with recorded responses. |
| NFR-5 | The system SHALL run on one machine (Python 3.12, SQLite) with no other infrastructure. |

## Open questions

1. **LLM provider and model** for the first adapter: pick by structured-output support, quality on the evaluation set and cost per chapter.
2. **Claim-level fidelity check:** add an LLM-judge pass that checks each source claim is present in the adaptation? Better fidelity, roughly doubles cost. Decide after the first evaluation run.
3. **Copyright:** check how far disability exceptions (Marrakesh Treaty; UK CDPA ss. 31A–31B; equivalents elsewhere) cover adapting uploaded textbooks before offering the system outside a pilot.
4. **Co-design:** recruit autistic, ADHD and dyslexic students to review presets and the evaluation rubric before the pilot.
