"""Operations shared by the API and the CLI."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from nueoro.adapt.pipeline import Context, actual_cost, adapt_document, estimate_cost
from nueoro.config import Settings
from nueoro.ingest.parse import parse
from nueoro.ingest.prepare import prepare_document
from nueoro.llm.client import LLMClient
from nueoro.models import Profile
from nueoro.render.html import render_document
from nueoro.store.db import Store


def open_store(settings: Settings) -> Store:
    return Store(settings.db_path, settings.uploads_dir)


def safe_filename(name: str) -> str:
    name = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120] or "upload"


def ingest_file(
    store: Store, settings: Settings, src: Path, filename: str, training_opt_in: bool = False
) -> dict:
    """Copy the upload into local storage, parse and prepare it, store it (R1, R13.1)."""
    doc_id = store.new_document_id()
    folder = store.upload_dir(doc_id)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / safe_filename(filename)
    try:
        shutil.copyfile(src, dest)
        doc = prepare_document(
            parse(dest, max_mb=settings.max_upload_mb, heading_level=settings.heading_level),
            settings.max_key_terms,
        )
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    store.create_document(doc_id, doc.title, dest.name, doc.format, doc.sections, training_opt_in)
    return summary(store, settings, doc_id)


def summary(store: Store, settings: Settings, doc_id: str) -> dict:
    d = store.get_document(doc_id)
    if d is None:
        raise KeyError(doc_id)
    sections = store.get_sections(doc_id)
    return {
        "id": doc_id,
        "title": d["title"],
        "filename": d["filename"],
        "format": d["format"],
        "status": d["status"],
        "training_opt_in": bool(d["training_opt_in"]),
        "sections": len(sections),
        "progress": store.progress(doc_id),
        "estimate": estimate_cost(sections, settings),
        "actual_cost": actual_cost(store, doc_id, settings),
    }


async def adapt(store: Store, settings: Settings, client: LLMClient, doc_id: str) -> str:
    return await adapt_document(Context(store, client, settings, document_id=doc_id))


def render(
    store: Store,
    doc_id: str,
    profile: Profile | None = None,
    *,
    static_url: str = "/static",
    inline_assets: bool = False,
) -> str:
    """Render from stored data only: never calls the LLM (R9.4)."""
    d = store.get_document(doc_id)
    if d is None:
        raise KeyError(doc_id)
    sections = store.get_sections(doc_id)
    adaptations = {s.id: store.section_adaptation(doc_id, s.id) for s in sections}
    return render_document(
        d["title"],
        sections,
        adaptations,
        profile,
        static_url=static_url,
        inline_assets=inline_assets,
        document_id=doc_id,
    )
