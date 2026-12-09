import csv
import json
from pathlib import Path

from nueoro.config import Settings
from nueoro.eval.run import load_eval_set, run


def test_eval_offline(tmp_path):
    settings = Settings(
        llm_provider="fake", price_in_per_mtok=5, price_out_per_mtok=25, _env_file=None
    )
    items = load_eval_set(Path("eval_data"))
    assert len(items) >= 3
    summary, stem = run(settings, Path("eval_data"), tmp_path, export=True)
    assert summary["validation_pass_rate"] == 1.0  # the echo provider returns the source
    assert summary["key_term_preservation_passed"] == 1.0
    assert summary["cost_usd"] > 0 and summary["sections"] == len(items)
    data = json.loads(stem.with_suffix(".json").read_text())
    assert data["summary"]["model"] == "fake-model" and len(data["sections"]) == len(items)
    assert "Validation pass rate" in stem.with_suffix(".md").read_text()
    with open(f"{stem}_review.csv") as f:
        rows = list(csv.DictReader(f))
    assert {"accuracy_1to5", "literalness_1to5"} <= set(rows[0])
    assert any(r["item"].startswith("glossary:") for r in rows)
