import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

from nueoro.api.app import create_app
from nueoro.config import RedactSecrets, Settings
from nueoro.llm.providers.fake import FakeLLMClient, echo_responder
from nueoro.store.db import Store


@pytest.fixture
def settings(tmp_path):
    return Settings(
        llm_provider="fake",
        data_dir=tmp_path / "data",
        price_in_per_mtok=5,
        price_out_per_mtok=25,
        _env_file=None,
    )


def _wait_done(c, doc_id):
    for _ in range(200):
        d = c.get(f"/documents/{doc_id}").json()
        if not d["running"] and d["status"] not in ("parsed", "adapting"):
            return d
        asyncio.run(asyncio.sleep(0.02))
    raise AssertionError("adaptation did not finish")


def test_end_to_end(settings, fixtures):
    client = FakeLLMClient(responder=echo_responder)
    with TestClient(create_app(settings, client=client)) as c:
        assert "Adapt a textbook chapter" in c.get("/").text
        with open(fixtures / "chapter.docx", "rb") as f:
            r = c.post("/documents", files={"file": ("chapter.docx", f)})
        assert r.status_code == 201, r.text
        d = r.json()
        assert d["title"] == "Chapter 3: Evolution" and d["sections"] == 2
        assert d["estimate"]["usd"] > 0 and not d["training_opt_in"]
        assert client.calls == []  # nothing sent before Adapt (R1.6)

        assert c.post(f"/documents/{d['id']}/adapt").status_code == 202
        done = _wait_done(c, d["id"])
        assert done["status"] == "done" and done["progress"]["done"] == 2
        assert done["actual_cost"]["usd"] > 0

        n_calls = len(client.calls)
        page = c.get(f"/documents/{d['id']}/read", params={"preset": ["adhd", "dyslexia"]})
        assert page.status_code == 200 and "f-chunked" in page.text and "f-ruler" in page.text
        assert len(client.calls) == n_calls  # rendering makes no LLM call (R9.4)

        sec = c.get(f"/documents/{d['id']}/sections/sec-1").json()
        assert sec["section_id"] == "sec-1" and sec["validation"]["passed"]
        assert c.get("/static/reader.js").status_code == 200

        assert c.delete(f"/documents/{d['id']}").status_code == 204
        assert c.get(f"/documents/{d['id']}").status_code == 404
        assert not (settings.uploads_dir / d["id"]).exists()


def test_render_never_calls_llm(settings, fixtures):
    store = Store(settings.db_path, settings.uploads_dir)
    with TestClient(
        create_app(settings, client=FakeLLMClient(responder=echo_responder), store=store)
    ) as c:
        with open(fixtures / "chapter.epub", "rb") as f:
            doc_id = c.post("/documents", files={"file": ("chapter.epub", f)}).json()["id"]
        c.post(f"/documents/{doc_id}/adapt")
        _wait_done(c, doc_id)
    with TestClient(
        create_app(settings, client=FakeLLMClient(raise_on_call=True), store=store)
    ) as c:
        for preset in ("autism", "adhd", "dyslexia"):
            assert c.get(f"/documents/{doc_id}/read", params={"preset": preset}).status_code == 200


def test_upload_errors(settings, fixtures):
    with TestClient(create_app(settings, client=FakeLLMClient(raise_on_call=True))) as c:
        with open(fixtures / "notes.txt", "rb") as f:
            r = c.post("/documents", files={"file": ("notes.txt", f)})
        assert r.status_code == 422 and "Unsupported file format" in r.json()["detail"]
        with open(fixtures / "scanned.pdf", "rb") as f:
            r = c.post("/documents", files={"file": ("scanned.pdf", f)})
        assert r.status_code == 422 and "Scanned PDFs" in r.json()["detail"]
        assert c.get("/documents/nope").status_code == 404
        assert list(settings.uploads_dir.iterdir()) == []  # rejected uploads are not kept


def test_redact_secrets():
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "key=%s", ("sk-ant-secret-123",), None)
    RedactSecrets(["sk-ant-secret-123"]).filter(rec)
    assert rec.getMessage() == "key=[redacted]"
