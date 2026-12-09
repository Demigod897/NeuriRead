"""Load versioned prompt files and build request messages (design §4.4, R7.4)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_VERSIONS = {"sentences": "v1", "aids": "v1"}

RETRY_HEADER = "Your previous answer failed these checks. Fix every one of them:"


@lru_cache
def load_prompt(kind: str, version: str) -> str:
    path = PROMPTS_DIR / f"{kind}.{version}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path.name}")
    return path.read_text().strip()


def _with_errors(user: str, errors: list[str]) -> str:
    if not errors:
        return user
    return user + "\n\n" + RETRY_HEADER + "\n" + "\n".join(f"- {e}" for e in errors)


def sentences_request(sentences: list[dict], key_terms: list[str], errors: list[str] = ()) -> str:
    user = json.dumps({"sentences": sentences, "key_terms": key_terms}, ensure_ascii=False)
    return _with_errors(user, list(errors))


def aids_request(heading: str, text: str, key_terms: list[str], errors: list[str] = ()) -> str:
    user = json.dumps(
        {"heading": heading, "text": text, "key_terms": key_terms}, ensure_ascii=False
    )
    return _with_errors(user, list(errors))


def parse_request(user: str) -> dict:
    """Recover the JSON payload from a (possibly retry) user message."""
    return json.loads(user.split("\n\n" + RETRY_HEADER)[0])
