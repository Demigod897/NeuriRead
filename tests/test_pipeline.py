import json

import pytest

from nueoro.adapt.pipeline import Context, actual_cost, adapt_document, adapt_section, estimate_cost
from nueoro.config import Settings
from nueoro.ingest.prepare import prepare_section
from nueoro.llm.prompting import parse_request
from nueoro.llm.providers.fake import FakeLLMClient, echo_responder
from nueoro.models import AidsOutput, Block, Section, SentencesOutput
from nueoro.store.db import Store

TEXT = (
    "Natural selection is the engine that drives evolution (Darwin, 1859). "
    "About 25 species of finches were described, as shown in Figure 3.2."
)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "db.sqlite", tmp_path / "uploads")
    yield s
    s.close()


def settings(**kw):
    return Settings(
        llm_provider="fake", price_in_per_mtok=5, price_out_per_mtok=25, _env_file=None, **kw
    )


def section(order=1, text=TEXT):
    return prepare_section(
        Section(
            id=f"sec-{order}",
            order=order,
            heading="Evolution",
            level=2,
            blocks=[Block(type="paragraph", text=text)],
        )
    )


def bad_sentences(user: str) -> str:
    """Drops content from every sentence (fails V3/V4/V6)."""
    data = parse_request(user)
    return SentencesOutput(
        sentences=[{"id": s["id"], "simplified": "It."} for s in data["sentences"]]
    ).model_dump_json()


def good_sentences(user: str) -> str:
    return echo_responder("", user, SentencesOutput)


def good_aids(user: str) -> str:
    return echo_responder("", user, AidsOutput)


class Router(FakeLLMClient):
    """Scripted per call type."""

    def __init__(self, sentences, aids):
        super().__init__()
        self.q = {"SentencesOutput": list(sentences), "AidsOutput": list(aids)}

    def _respond(self, system, user, schema):
        return self.q[schema.__name__].pop(0)(user)


async def test_happy_path_unmasks(store):
    sec = section()
    ctx = Context(store, FakeLLMClient(responder=echo_responder), settings())
    a = await adapt_section(ctx, sec)
    assert a.validation.passed and a.validation.attempts == 1 and not a.flagged
    assert "(Darwin, 1859)" in a.sentences[0].simplified
    assert "Figure 3.2" in a.sentences[1].simplified
    assert set(g.term for g in a.aids.glossary) == set(sec.key_terms)


async def test_fail_then_pass(store):
    client = Router([bad_sentences, good_sentences], [good_aids])
    ctx = Context(store, client, settings(), document_id=None)
    a = await adapt_section(ctx, section())
    assert a.validation.passed and a.validation.attempts == 2
    retry_user = [u for name, _, u in client.calls if name == "SentencesOutput"][1]
    assert "Your previous answer failed these checks" in retry_user


async def test_fail_all_attempts_falls_back(store):
    client = Router([bad_sentences] * 3, [lambda u: "not json"] * 3)
    a = await adapt_section(Context(store, client, settings()), section())
    sec = section()
    assert not a.validation.passed and a.validation.attempts == 3
    assert a.flagged_sentence_ids == [s.id for s in sec.sentences]
    assert a.sentences[0].simplified.startswith("Natural selection is the engine")
    assert "(Darwin, 1859)" in a.sentences[0].simplified  # fallback is unmasked too
    assert a.aids is None
    assert len(client.calls) == 6


async def test_cache_hit_makes_no_call(store):
    sec = section()
    await adapt_section(Context(store, FakeLLMClient(responder=echo_responder), settings()), sec)
    again = await adapt_section(Context(store, FakeLLMClient(raise_on_call=True), settings()), sec)
    assert again.validation.passed


async def test_calls_logged(store):
    store.create_document("d1", "T", "f.docx", "docx", [section()])
    ctx = Context(store, FakeLLMClient(responder=echo_responder), settings(), document_id="d1")
    assert await adapt_document(ctx) == "done"
    calls = store.calls("d1")
    assert {c["kind"] for c in calls} == {"sentences", "aids"}
    assert all(c["prompt_version"] == "v1" and c["passed"] for c in calls)
    assert actual_cost(store, "d1", ctx.settings)["usd"] > 0


class Crash(BaseException):
    pass


async def test_resume_after_crash(store):
    secs = [
        section(i, f"Section {i} explains photosynthesis in plants number {i}.")
        for i in range(1, 6)
    ]
    store.create_document("d1", "T", "f.docx", "docx", secs)

    class Crashing(FakeLLMClient):
        def _respond(self, system, user, schema):
            if '"s-3-1"' in user:
                raise Crash()
            return echo_responder(system, user, schema)

    ctx = Context(store, Crashing(), settings(concurrency=1), document_id="d1")
    with pytest.raises(Crash):
        await adapt_document(ctx)
    assert store.progress("d1")["done"] == 2

    client = FakeLLMClient(responder=echo_responder)
    status = await adapt_document(Context(store, client, settings(concurrency=1), document_id="d1"))
    assert status == "done"
    sections_called = {
        json.dumps(parse_request(u)) for name, _, u in client.calls if name == "AidsOutput"
    }
    assert len(sections_called) == 3  # only sections 3, 4 and 5


def test_estimate_cost():
    est = estimate_cost([section()], settings())
    assert est["tokens_in"] > 0 and est["usd"] > 0
