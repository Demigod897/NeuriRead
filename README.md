# NeuriRead

NeuriRead adapts academic textbooks for autistic, ADHD and dyslexic students **without lowering the academic level**: every concept and technical term in the source is kept.
An LLM does only the language work (explaining figurative language, making implicit meaning explicit, writing study aids, simplifying sentences) and returns it as structured JSON.
Python does everything else: parsing uploads, checking that the adaptation is faithful to the original, and rendering it to suit each reader (fonts, spacing, chunking, focus mode, text-to-speech, original/adapted toggle).
We start with LLM API calls as a proof of concept and later fine-tune a small open model for the task.

See [PLAN.md](PLAN.md) for the stages.
