import pytest

from nueoro.models import (
    AidsOutput,
    Block,
    Section,
    SectionAdaptation,
    Sentence,
    SentenceAdaptation,
    ValidationResult,
)
from nueoro.store.db import Store, cache_key, section_text_hash


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "db.sqlite", tmp_path / "uploads")
    yield s
    s.close()


def _section(order=1, text="Mass is a measure of inertia."):
    return Section(
        id=f"sec-{order}",
        order=order,
        heading="Mass",
        level=2,
        blocks=[Block(type="paragraph", text=text, sentence_ids=[f"s-{order}-1"])],
        sentences=[Sentence(id=f"s-{order}-1", text=text)],
        key_terms=["mass", "inertia"],
    )


def _adaptation(section_id="sec-1"):
    return SectionAdaptation(
        section_id=section_id,
        sentences=[SentenceAdaptation(id="s-1-1", simplified="Mass measures inertia.")],
        aids=AidsOutput(preview="About mass.", key_points=["a", "b", "c"], glossary=[]),
        model="m",
        prompt_versions={"sentences": "v1", "aids": "v1"},
        validation=ValidationResult(passed=True, attempts=1),
    )


def test_migration_is_idempotent(tmp_path):
    Store(tmp_path / "db.sqlite", tmp_path / "u").close()
    s = Store(tmp_path / "db.sqlite", tmp_path / "u")
    assert s._one("PRAGMA user_version")[0] == 1
    assert s._one("PRAGMA journal_mode")[0] == "wal"
    s.close()


def test_document_crud(store):
    doc_id = store.create_document("d1", "Physics", "p.docx", "docx", [_section(1), _section(2)])
    assert store.get_document(doc_id)["title"] == "Physics"
    assert [s.id for s in store.get_sections(doc_id)] == ["sec-1", "sec-2"]
    store.set_section_status(doc_id, "sec-1", "done")
    assert store.progress(doc_id) == {
        "total": 2,
        "done": 1,
        "flagged": 0,
        "failed": 0,
        "remaining": 1,
    }


def test_delete_removes_everything(store):
    for d in ("d1", "d2"):
        store.create_document(d, "T", "f.docx", "docx", [_section(1)])
        store.upload_dir(d).mkdir(parents=True)
        (store.upload_dir(d) / "f.docx").write_bytes(b"x")
    shared = cache_key("h", {"sentences": "v1"}, "m")
    only_d1 = cache_key("h2", {"sentences": "v1"}, "m")
    store.put_adaptation(shared, "h", _adaptation())
    store.put_adaptation(only_d1, "h2", _adaptation())
    store.link_adaptation("d1", "sec-1", only_d1)
    store.link_adaptation("d2", "sec-1", shared)
    store.log_call(
        document_id="d1",
        section_id="sec-1",
        kind="sentences",
        model="m",
        prompt_version="v1",
        attempt=1,
        tokens_in=1,
        tokens_out=1,
        latency_ms=1,
        passed=True,
        errors=[],
    )

    store.delete_document("d1")

    assert store.get_document("d1") is None
    assert store.get_sections("d1") == []
    assert store.calls("d1") == []
    assert not store.upload_dir("d1").exists()
    assert store.get_adaptation(only_d1) is None
    assert store.get_adaptation(shared) is not None  # still used by d2
    assert store.get_document("d2") is not None


def test_cache_key():
    sec = _section()
    h = section_text_hash(sec)
    pv = {"sentences": "v1", "aids": "v1"}
    assert cache_key(h, pv, "m") == cache_key(section_text_hash(_section()), dict(pv), "m")
    assert cache_key(h, pv, "m") != cache_key(h, pv, "m2")
    assert cache_key(h, pv, "m") != cache_key(h, {**pv, "aids": "v2"}, "m")
    assert cache_key(h, pv, "m") != cache_key(h, pv, "m", schema_version="2")
    assert h != section_text_hash(_section(text="Mass is a measure of inertia!"))


def test_cache_get_put(store):
    key = cache_key("h", {"sentences": "v1"}, "m")
    assert store.get_adaptation(key) is None
    store.put_adaptation(key, "h", _adaptation())
    assert store.get_adaptation(key) == _adaptation()
