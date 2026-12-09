"""Offline LLM client for tests and dry runs (NFR-4).

Responses come from, in order: a recordings directory keyed by request hash, a scripted queue,
or a responder function. `FakeLLMClient(raise_on_call=True)` proves code makes no LLM call.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from nueoro.llm.client import LLMResult, parse_output
from nueoro.llm.prompting import parse_request
from nueoro.models import AidsOutput, GlossaryEntry, SentencesOutput

Responder = Callable[[str, str, type[BaseModel]], str]


class LLMCalledError(AssertionError):
    pass


def request_hash(system: str, user: str, schema: type[BaseModel]) -> str:
    return hashlib.sha256(f"{schema.__name__}\0{system}\0{user}".encode()).hexdigest()[:24]


class FakeLLMClient:
    def __init__(
        self,
        *,
        recordings: Path | None = None,
        script: list[str | Callable[[str], str]] | None = None,
        responder: Responder | None = None,
        raise_on_call: bool = False,
        model: str = "fake-model",
    ):
        self.recordings = recordings
        self.script = list(script or [])
        self.responder = responder
        self.raise_on_call = raise_on_call
        self.model = model
        self.calls: list[tuple[str, str, str]] = []  # (schema name, system, user)

    async def complete_json(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        if self.raise_on_call:
            raise LLMCalledError("LLM was called but this code path must not call it")
        self.calls.append((schema.__name__, system, user))
        raw = self._respond(system, user, schema)
        parsed, err = parse_output(raw, schema)
        return LLMResult(
            raw=raw,
            parsed=parsed,
            parse_error=err,
            tokens_in=len(system + user) // 4,
            tokens_out=len(raw) // 4,
            latency_ms=1,
            model=self.model,
        )

    def _respond(self, system: str, user: str, schema: type[BaseModel]) -> str:
        if self.recordings is not None:
            path = self.recordings / f"{request_hash(system, user, schema)}.json"
            if path.exists():
                return json.loads(path.read_text())["raw"]
        if self.script:
            item = self.script.pop(0)
            return item(user) if callable(item) else item
        if self.responder is not None:
            return self.responder(system, user, schema)
        raise LLMCalledError(f"No recorded or scripted response for {schema.__name__}")


def echo_responder(system: str, user: str, schema: type[BaseModel]) -> str:
    """A valid, faithful (unchanged) adaptation: lets the pipeline run end to end offline."""
    data = parse_request(user)
    if schema is SentencesOutput:
        out = SentencesOutput(
            sentences=[
                {"id": s["id"], "simplified": s["text"], "figurative": [], "implicit": None}
                for s in data["sentences"]
            ]
        )
    elif schema is AidsOutput:
        terms = data.get("key_terms", [])
        out = AidsOutput(
            preview=f"This section is about {data['heading']}.",
            key_points=[f"Key point {i} of {data['heading']}." for i in range(1, 4)],
            glossary=[GlossaryEntry(term=t, definition=f"Definition of {t}.") for t in terms],
            steps=None,
        )
    else:
        raise LLMCalledError(f"echo_responder cannot answer {schema.__name__}")
    return out.model_dump_json()
