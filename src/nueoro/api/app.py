"""FastAPI routes (design §4.8)."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape

from nueoro import service
from nueoro.config import Settings, get_settings
from nueoro.ingest.parse import ParseError
from nueoro.llm.client import LLMClient, make_client
from nueoro.render.html import STATIC
from nueoro.render.profiles import build_profile
from nueoro.store.db import Store

log = logging.getLogger(__name__)
TEMPLATES = Environment(
    loader=FileSystemLoader(Path(__file__).parent.parent / "render" / "templates"),
    autoescape=select_autoescape(["html", "j2"]),
)
PRESET_NAMES = ("autism", "adhd", "dyslexia")


def create_app(
    settings: Settings | None = None, client: LLMClient | None = None, store: Store | None = None
) -> FastAPI:
    settings = settings or get_settings()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["store"] = store or service.open_store(settings)
        state["client"] = client or make_client(settings)
        state["store"].reset_interrupted()
        state["jobs"] = {}
        state["sem"] = asyncio.Semaphore(1)  # one document at a time; sections run concurrently
        yield
        for task in state["jobs"].values():
            task.cancel()
        if store is None:
            state["store"].close()

    app = FastAPI(title="NeuriRead", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def _store() -> Store:
        return state["store"]

    def _summary(doc_id: str) -> dict:
        try:
            s = service.summary(_store(), settings, doc_id)
        except KeyError:
            raise HTTPException(404, "Document not found") from None
        s["running"] = doc_id in state["jobs"] and not state["jobs"][doc_id].done()
        return s

    @app.get("/", response_class=HTMLResponse)
    async def home() -> str:
        docs = _store().list_documents()
        return TEMPLATES.get_template("upload.html.j2").render(
            docs=docs,
            max_mb=settings.max_upload_mb,
            model=settings.llm_model,
            uploads_dir=str(settings.uploads_dir.resolve()),
        )

    @app.post("/documents", status_code=201)
    async def upload(
        file: Annotated[UploadFile, File()], training_opt_in: Annotated[bool, Form()] = False
    ) -> dict:
        limit = settings.max_upload_mb * 1024 * 1024
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / service.safe_filename(file.filename or "upload")
            size = 0
            with path.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(
                            413, f"File is larger than the limit of {settings.max_upload_mb} MB."
                        )
                    out.write(chunk)
            try:
                return await run_in_threadpool(
                    service.ingest_file,
                    _store(),
                    settings,
                    path,
                    file.filename or path.name,
                    training_opt_in,
                )
            except ParseError as e:
                raise HTTPException(422, str(e)) from None

    @app.get("/documents/{doc_id}")
    async def get_document(doc_id: str) -> dict:
        return _summary(doc_id)

    @app.post("/documents/{doc_id}/adapt", status_code=202)
    async def start_adapt(doc_id: str) -> dict:
        _summary(doc_id)
        job = state["jobs"].get(doc_id)
        if job is not None and not job.done():
            raise HTTPException(409, "Adaptation is already running for this document.")

        async def run() -> None:
            async with state["sem"]:
                try:
                    await service.adapt(_store(), settings, state["client"], doc_id)
                except Exception as e:  # keep the server alive; record the failure
                    log.exception("adaptation failed for %s", doc_id)
                    _store().set_document_status(doc_id, "failed", str(e)[:500])

        state["jobs"][doc_id] = asyncio.create_task(run())
        return _summary(doc_id) | {"running": True}

    @app.get("/documents/{doc_id}/read", response_class=HTMLResponse)
    async def read(doc_id: str, preset: Annotated[list[str], Query()] = ["autism"]) -> str:  # noqa: B006
        presets = [p for p in preset if p in PRESET_NAMES]
        try:
            return service.render(_store(), doc_id, build_profile(presets))  # no LLM (R9.4)
        except KeyError:
            raise HTTPException(404, "Document not found") from None

    @app.get("/documents/{doc_id}/sections/{section_id}")
    async def section(doc_id: str, section_id: str) -> JSONResponse:
        _summary(doc_id)
        a = _store().section_adaptation(doc_id, section_id)
        if a is None:
            raise HTTPException(404, "This section has not been adapted yet.")
        return JSONResponse(a.model_dump(mode="json"))

    @app.delete("/documents/{doc_id}", status_code=204)
    async def delete(doc_id: str) -> None:
        _summary(doc_id)
        job = state["jobs"].pop(doc_id, None)
        if job is not None and not job.done():
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
        _store().delete_document(doc_id)

    return app


def app() -> FastAPI:  # for `uvicorn nueoro.api.app:app --factory`
    return create_app()
