"""Anthropic Messages API adapter using native structured outputs (design §4.3).

Transport retries (timeouts, 429, 5xx) are done by the SDK with exponential backoff
(max_retries). Validation retries are the pipeline's job, not this adapter's.
"""

from __future__ import annotations

import logging
import time

import anthropic
from pydantic import BaseModel

from nueoro.config import Settings
from nueoro.llm.client import LLMError, LLMResult, parse_output, strict_json_schema

log = logging.getLogger(__name__)

# Models that accept server-side refusal fallbacks ("default" routing by refusal category).
FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-fable-5", "claude-sonnet-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000


class AnthropicClient:
    def __init__(self, settings: Settings, http_client=None):
        key = settings.api_key()
        self.model = settings.llm_model
        self.effort = settings.llm_effort
        self._client = anthropic.AsyncAnthropic(
            api_key=key, max_retries=5, timeout=settings.llm_timeout_s, http_client=http_client
        )
        self._fallbacks = self.model.startswith(FALLBACK_MODELS)
        self._schemas: dict[type[BaseModel], dict] = {}

    def _schema(self, schema: type[BaseModel]) -> dict:
        if schema not in self._schemas:  # stable per call type, so the prompt cache holds
            self._schemas[schema] = strict_json_schema(schema)
        return self._schemas[schema]

    async def complete_json(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        output_config: dict = {"format": {"type": "json_schema", "schema": self._schema(schema)}}
        if self.effort:
            output_config["effort"] = self.effort
        kwargs: dict = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
        )
        if self._fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")

        start = time.perf_counter()
        try:
            resp = await self._client.beta.messages.create(**kwargs)
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic rejected the API key (401)") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Bad request to Anthropic: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Still rate limited after retries") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API") from e
        latency_ms = int((time.perf_counter() - start) * 1000)

        usage = resp.usage
        tokens_in = (
            (usage.input_tokens or 0)
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0)
        )
        tokens_out = usage.output_tokens or 0
        raw = "".join(b.text for b in resp.content if b.type == "text")
        log.info(
            "llm call model=%s in=%d out=%d latency_ms=%d stop=%s request_id=%s",
            resp.model,
            tokens_in,
            tokens_out,
            latency_ms,
            resp.stop_reason,
            getattr(resp, "_request_id", None),
        )

        if resp.stop_reason == "refusal":
            cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            parsed, err = None, f"model refused (category: {cat})"
        elif resp.stop_reason == "max_tokens":
            parsed, err = None, "output was cut off at the token limit"
        else:
            parsed, err = parse_output(raw, schema)
        return LLMResult(
            raw=raw,
            parsed=parsed,
            parse_error=err,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            model=resp.model,
            extra={"stop_reason": resp.stop_reason},
        )
