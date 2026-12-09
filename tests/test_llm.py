import json

import httpx2
import pytest

from nueoro.config import ConfigError, Settings
from nueoro.llm.client import make_client, strict_json_schema
from nueoro.llm.prompting import RETRY_HEADER, load_prompt, parse_request, sentences_request
from nueoro.llm.providers.anthropic import AnthropicClient
from nueoro.llm.providers.fake import FakeLLMClient, LLMCalledError, echo_responder, request_hash
from nueoro.models import AidsOutput, SentencesOutput


def test_strict_schema():
    s = strict_json_schema(SentencesOutput)
    assert "$defs" not in json.dumps(s) and "$ref" not in json.dumps(s)
    item = s["properties"]["sentences"]["items"]
    assert item["additionalProperties"] is False
    assert item["required"] == ["id", "simplified", "figurative", "implicit"]
    a = strict_json_schema(AidsOutput)
    assert "minItems" not in json.dumps(a)


def test_prompts_load():
    assert "Return every id exactly once" in load_prompt("sentences", "v1")
    assert "glossary" in load_prompt("aids", "v1")
    with pytest.raises(FileNotFoundError):
        load_prompt("sentences", "v99")


def test_retry_request_roundtrip():
    user = sentences_request([{"id": "s-1-1", "text": "x"}], ["t"], ["s-1-1: missing"])
    assert RETRY_HEADER in user and parse_request(user)["key_terms"] == ["t"]


def test_missing_key_fails_naming_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        Settings(llm_provider="anthropic", _env_file=None)


async def test_fake_recordings_script_and_raise(tmp_path):
    user = sentences_request([{"id": "s-1-1", "text": "Hi."}], [])
    system = "sys"
    raw = SentencesOutput(sentences=[{"id": "s-1-1", "simplified": "Hi."}]).model_dump_json()
    (tmp_path / f"{request_hash(system, user, SentencesOutput)}.json").write_text(
        json.dumps({"raw": raw})
    )
    rec = FakeLLMClient(recordings=tmp_path)
    assert (await rec.complete_json(system, user, SentencesOutput)).parsed.sentences[
        0
    ].id == "s-1-1"
    scripted = FakeLLMClient(script=["not json"])
    assert (await scripted.complete_json(system, user, SentencesOutput)).parse_error
    with pytest.raises(LLMCalledError):
        await FakeLLMClient(raise_on_call=True).complete_json(system, user, SentencesOutput)


def test_factory():
    assert isinstance(make_client(Settings(llm_provider="fake", _env_file=None)), FakeLLMClient)


RECORDED_RESPONSE = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [
        {
            "type": "text",
            "text": json.dumps(
                {
                    "sentences": [
                        {"id": "s-1-1", "simplified": "Hi.", "figurative": [], "implicit": None}
                    ]
                }
            ),
        }
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "stop_details": None,
    "usage": {
        "input_tokens": 120,
        "output_tokens": 30,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    },
}


async def test_anthropic_recorded_exchange():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["headers"] = {k.lower(): v for k, v in request.headers.items()}
        return httpx2.Response(200, json=RECORDED_RESPONSE)

    settings = Settings(
        llm_provider="anthropic",
        llm_model="claude-opus-5-5",
        anthropic_api_key="sk-test",
        llm_effort="low",
        _env_file=None,
    )
    client = AnthropicClient(
        settings, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    user = sentences_request([{"id": "s-1-1", "text": "Hi."}], [])
    res = await client.complete_json("system prompt", user, SentencesOutput)

    assert res.parsed.sentences[0].simplified == "Hi." and res.parse_error is None
    assert (res.tokens_in, res.tokens_out, res.model) == (120, 30, "claude-opus-5-5")
    body = seen["body"]
    assert seen["url"].endswith("/v1/messages")
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in body
    auth = seen["headers"].get("x-api-key") or seen["headers"].get("authorization", "")
    assert auth.endswith("sk-test")


async def test_anthropic_refusal_is_parse_error():
    resp = {
        **RECORDED_RESPONSE,
        "stop_reason": "refusal",
        "content": [],
        "stop_details": {"type": "refusal", "category": None, "explanation": None},
    }
    settings = Settings(
        llm_provider="anthropic",
        llm_model="claude-opus-5-5",
        anthropic_api_key="sk-test",
        _env_file=None,
    )
    client = AnthropicClient(
        settings,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=resp))
        ),
    )
    res = await client.complete_json("s", sentences_request([], []), SentencesOutput)
    assert res.parsed is None and "refused" in res.parse_error


async def test_echo_responder_valid():
    c = FakeLLMClient(responder=echo_responder)
    res = await c.complete_json(
        "s", sentences_request([{"id": "a", "text": "B."}], []), SentencesOutput
    )
    assert res.parsed.sentences[0].simplified == "B."
