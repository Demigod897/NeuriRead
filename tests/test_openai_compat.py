import json

import httpx
import pytest

from nueoro.config import ConfigError, Settings
from nueoro.llm.client import LLMError, make_client, parse_output
from nueoro.llm.prompting import sentences_request
from nueoro.llm.providers import openai_compat
from nueoro.llm.providers.openai_compat import OpenAICompatClient
from nueoro.models import SentencesOutput

OUT = {"sentences": [{"id": "s-1-1", "simplified": "Hi.", "figurative": [], "implicit": None}]}


OUT_JSON = json.dumps(OUT)


def _resp(content=OUT_JSON, finish="stop", **message):
    return {
        "id": "c1",
        "model": "served-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, **message},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


def _client(handler, **kw):
    settings = Settings(
        llm_provider="openai_compat",
        llm_model="m",
        _env_file=None,
        **{"llm_api_key": "sk-test", **kw},
    )
    return OpenAICompatClient(
        settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


USER = sentences_request([{"id": "s-1-1", "text": "Hi."}], [])


async def test_json_schema_mode():
    seen = {}

    def handler(r):
        seen["url"], seen["body"], seen["auth"] = (
            str(r.url),
            json.loads(r.content),
            r.headers.get("authorization"),
        )
        return httpx.Response(200, json=_resp())

    res = await _client(handler, llm_effort="low").complete_json("sys", USER, SentencesOutput)
    assert res.parsed.sentences[0].simplified == "Hi."
    assert (res.tokens_in, res.tokens_out, res.model) == (100, 20, "served-model")
    b = seen["body"]
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert b["response_format"]["type"] == "json_schema"
    assert b["response_format"]["json_schema"]["strict"] is True
    assert b["reasoning_effort"] == "low" and "max_completion_tokens" in b
    assert b["messages"][0] == {"role": "system", "content": "sys"}


async def test_prompt_mode_local_server_with_fences():
    seen = {}

    def handler(r):
        seen["body"], seen["auth"] = json.loads(r.content), r.headers.get("authorization")
        return httpx.Response(200, json=_resp("Sure!\n```json\n" + json.dumps(OUT) + "\n```"))

    settings = Settings(
        llm_provider="openai_compat",
        llm_model="qwen3.5-4b",
        _env_file=None,
        llm_base_url="http://localhost:8000/v1",
        llm_json_mode="prompt",
    )
    c = OpenAICompatClient(
        settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    res = await c.complete_json("sys", USER, SentencesOutput)
    assert res.parsed is not None
    b = seen["body"]
    assert "response_format" not in b and "reasoning_effort" not in b and "max_tokens" in b
    assert "JSON Schema" in b["messages"][0]["content"]
    assert seen["auth"] is None  # local server: no key needed


async def test_retries_on_429_then_succeeds(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(openai_compat.asyncio, "sleep", no_sleep)
    calls = []

    def handler(r):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(
                429, headers={"retry-after": "1"}, json={"error": {"message": "slow"}}
            )
        return httpx.Response(200, json=_resp())

    res = await _client(handler).complete_json("s", USER, SentencesOutput)
    assert res.parsed is not None and len(calls) == 3


async def test_client_error_not_retried():
    calls = []

    def handler(r):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "bad schema"}})

    with pytest.raises(LLMError, match="400: bad schema"):
        await _client(handler).complete_json("s", USER, SentencesOutput)
    assert len(calls) == 1


async def test_refusal_and_truncation():
    r1 = await _client(lambda r: httpx.Response(200, json=_resp(None, refusal="no"))).complete_json(
        "s", USER, SentencesOutput
    )
    assert r1.parsed is None and "refused" in r1.parse_error
    r2 = await _client(
        lambda r: httpx.Response(200, json=_resp("{", finish="length"))
    ).complete_json("s", USER, SentencesOutput)
    assert r2.parsed is None and "cut off" in r2.parse_error


def test_config_rules(monkeypatch):
    for v in ("LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        Settings(llm_provider="openai_compat", llm_model="gpt", _env_file=None)
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        Settings(
            llm_provider="openai_compat", llm_base_url="http://localhost:11434/v1", _env_file=None
        )
    s = Settings(
        llm_provider="openai_compat",
        llm_model="llama",
        _env_file=None,
        llm_base_url="http://localhost:11434/v1",
    )
    assert isinstance(make_client(s), OpenAICompatClient)
    s2 = Settings(llm_provider="openai_compat", llm_model="g", openai_api_key="k", _env_file=None)
    assert s2.api_key() == "k"


def test_parse_output_tolerates_prose():
    parsed, err = parse_output('Here you go: {"sentences": []} hope it helps', SentencesOutput)
    assert err is None and parsed.sentences == []
