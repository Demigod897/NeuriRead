"""Adapter for any OpenAI-compatible Chat Completions endpoint (design §4.3, R7.3).

Covers OpenAI, Gemini (OpenAI-compatible endpoint), DeepSeek, Qwen/DashScope, Mistral, OpenRouter,
Together, Groq, and self-hosted servers such as vLLM, SGLang, llama.cpp and Ollama, which is how a
fine-tuned NeuriRead model will be served.

JSON is requested in one of three ways (LLM_JSON_MODE): strict structured outputs ("json_schema"),
JSON mode plus the schema in the prompt ("json_object"), or the schema in the prompt only
("prompt"). Python validates the result either way, so a weaker mode only means more retries.
Transport errors (timeouts, 429, 5xx) are retried here with exponential backoff.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from nueoro.config import Settings
from nueoro.llm.client import LLMError, LLMResult, parse_output, strict_json_schema

log = logging.getLogger(__name__)

MAX_OUTPUT_TOKENS = 16000
TRANSPORT_TRIES = 5
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
SCHEMA_INSTRUCTION = (
    "\n\nReturn only one JSON object that matches this JSON Schema, with no other text, "
    "no code fences and no comments:\n"
)


class OpenAICompatClient:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None):
        self.model = settings.llm_model
        self.effort = settings.llm_effort
        self.json_mode = settings.llm_json_mode
        self.url = settings.llm_base_url.rstrip("/") + "/chat/completions"
        # OpenAI's own API wants max_completion_tokens (reasoning models reject max_tokens);
        # most other servers only know max_tokens.
        host = urlparse(settings.llm_base_url).hostname or ""
        self._max_tokens_field = (
            "max_completion_tokens" if host.endswith("openai.com") else "max_tokens"
        )
        headers = {"Content-Type": "application/json"}
        key = settings.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self._http = http_client or httpx.AsyncClient(timeout=settings.llm_timeout_s)
        self._headers = headers
        self._schemas: dict[type[BaseModel], dict] = {}

    def _schema(self, schema: type[BaseModel]) -> dict:
        if schema not in self._schemas:
            self._schemas[schema] = strict_json_schema(schema)
        return self._schemas[schema]

    def _body(self, system: str, user: str, schema: type[BaseModel]) -> dict:
        js = self._schema(schema)
        if self.json_mode != "json_schema":
            system = system + SCHEMA_INSTRUCTION + json.dumps(js)
        body: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            self._max_tokens_field: MAX_OUTPUT_TOKENS,
        }
        if self.json_mode == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": js},
            }
        elif self.json_mode == "json_object":
            body["response_format"] = {"type": "json_object"}
        if self.effort:
            body["reasoning_effort"] = self.effort
        return body

    async def _post(self, body: dict) -> dict:
        delay = 1.0
        for attempt in range(1, TRANSPORT_TRIES + 1):
            try:
                r = await self._http.post(self.url, json=body, headers=self._headers)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                if attempt == TRANSPORT_TRIES:
                    raise LLMError(f"Could not reach {self.url}: {type(e).__name__}") from e
            else:
                if r.status_code < 400:
                    return r.json()
                if r.status_code not in RETRY_STATUS or attempt == TRANSPORT_TRIES:
                    raise LLMError(f"LLM API error {r.status_code}: {_error_message(r)}")
                retry_after = r.headers.get("retry-after")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = max(delay, min(float(retry_after), 60.0))
            log.info("transport retry %d after %.1fs", attempt, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
        raise LLMError("unreachable")  # pragma: no cover

    async def complete_json(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        start = time.perf_counter()
        data = await self._post(self._body(system, user, schema))
        latency_ms = int((time.perf_counter() - start) * 1000)

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        raw = message.get("content") or ""
        usage = data.get("usage") or {}
        finish = choice.get("finish_reason")
        model = data.get("model") or self.model
        log.info(
            "llm call model=%s in=%s out=%s latency_ms=%d finish=%s",
            model,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            latency_ms,
            finish,
        )

        if message.get("refusal"):
            parsed, err = None, f"model refused: {str(message['refusal'])[:200]}"
        elif finish == "length":
            parsed, err = None, "output was cut off at the token limit"
        else:
            parsed, err = parse_output(raw, schema)
        return LLMResult(
            raw=raw,
            parsed=parsed,
            parse_error=err,
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
            model=model,
            extra={"finish_reason": finish},
        )


def _error_message(r: httpx.Response) -> str:
    try:
        err = r.json().get("error")
        msg = err.get("message") if isinstance(err, dict) else err
    except (ValueError, AttributeError):
        msg = r.text
    return str(msg or r.reason_phrase)[:300]
