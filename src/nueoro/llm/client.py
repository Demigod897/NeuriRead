"""The single LLM interface (design §4.3, R7.3). Provider adapters live in `providers/`."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from nueoro.config import Settings


@dataclass
class LLMResult:
    raw: str
    parsed: BaseModel | None
    parse_error: str | None
    tokens_in: int
    tokens_out: int
    latency_ms: int
    model: str
    extra: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    async def complete_json(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult: ...


class LLMError(RuntimeError):
    """The provider could not produce a response (after transport retries)."""


def extract_json(raw: str) -> str:
    """Tolerate models without constrained decoding: strip code fences and surrounding prose."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def parse_output(raw: str, schema: type[BaseModel]) -> tuple[BaseModel | None, str | None]:
    try:
        return schema.model_validate_json(extract_json(raw)), None
    except ValidationError as e:
        msgs = [
            f"{'.'.join(str(p) for p in err['loc']) or 'output'}: {err['msg']}"
            for err in e.errors()[:5]
        ]
        return None, "; ".join(msgs)


def strict_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON Schema → the strict core that structured-output modes accept.

    Inlines $defs, sets additionalProperties=false and marks every property required (optional
    fields stay nullable). Length limits are not included; Python validates those.
    """
    raw = schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            out = {
                k: walk(v)
                for k, v in node.items()
                if k not in ("title", "default", "minItems", "maxItems", "minLength", "maxLength")
            }
            if out.get("type") == "object":
                out["additionalProperties"] = False
                out["required"] = list(out.get("properties", {}))
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(raw)


def make_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "anthropic":
        from nueoro.llm.providers.anthropic import AnthropicClient

        return AnthropicClient(settings)
    if settings.llm_provider == "openai_compat":
        from nueoro.llm.providers.openai_compat import OpenAICompatClient

        return OpenAICompatClient(settings)
    if settings.llm_provider == "fake":
        from nueoro.llm.providers.fake import FakeLLMClient, echo_responder

        return FakeLLMClient(responder=echo_responder, model=settings.llm_model)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
