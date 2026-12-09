# Evaluation set

One JSON file per section:

```json
{
  "id": "bio-natural-selection",
  "subject": "biology",
  "source": "Book title, chapter and section, with URL",
  "license": "CC BY 4.0",
  "heading": "Section heading",
  "paragraphs": ["Paragraph one…", "Paragraph two…"],
  "emphasis": ["terms bold or italic in the source"],
  "expected_terms": ["hand-labelled key terms that must survive"]
}
```

Requirement R15.1 asks for at least 20 sections from at least 4 subjects of openly licensed textbooks (for example OpenStax, CC BY 4.0, with attribution in `source`). The three files here are hand-written seeds so the harness runs; they do not count toward that set.

Run: `uv run nueoro eval --provider fake` (offline) or `uv run nueoro eval` (real model, costs money). Add `--export-review` for the reviewer CSV.
