"""Command line: nueoro ingest | adapt | render | list | delete | serve | eval (design §4.9)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from nueoro import service
from nueoro.config import ConfigError, Settings, install_log_redaction
from nueoro.ingest.parse import ParseError
from nueoro.llm.client import make_client
from nueoro.render.html import STATIC
from nueoro.render.profiles import build_profile


def _settings(args) -> Settings:
    overrides = {}
    if getattr(args, "provider", None):
        overrides["llm_provider"] = args.provider
        if args.provider == "fake":
            overrides["llm_model"] = "fake-model"
    settings = Settings(**overrides)
    install_log_redaction(settings)
    return settings


def cmd_ingest(args) -> int:
    settings = _settings(args)
    store = service.open_store(settings)
    path = Path(args.file)
    try:
        s = service.ingest_file(store, settings, path, path.name, args.opt_in)
    except ParseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(s, indent=2))
    return 0


def cmd_adapt(args) -> int:
    settings = _settings(args)
    store = service.open_store(settings)
    status = asyncio.run(service.adapt(store, settings, make_client(settings), args.doc_id))
    print(json.dumps(service.summary(store, settings, args.doc_id), indent=2))
    return 0 if status != "failed" else 1


def cmd_render(args) -> int:
    settings = _settings(args)
    store = service.open_store(settings)
    presets = [p.strip() for p in args.preset.split(",") if p.strip()]
    html = service.render(
        store,
        args.doc_id,
        build_profile(presets),
        static_url=STATIC.resolve().as_uri(),
        inline_assets=True,
    )
    Path(args.output).write_text(html)
    print(f"wrote {args.output}")
    return 0


def cmd_list(args) -> int:
    store = service.open_store(_settings(args))
    for d in store.list_documents():
        print(f"{d['id']}  {d['status']:<16} {d['title']}")
    return 0


def cmd_delete(args) -> int:
    store = service.open_store(_settings(args))
    store.delete_document(args.doc_id)
    print(f"deleted {args.doc_id}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    _settings(args)  # fail fast on missing configuration
    uvicorn.run("nueoro.api.app:app", factory=True, host=args.host, port=args.port)
    return 0


def cmd_eval(args) -> int:
    from nueoro.eval.run import main as eval_main

    return eval_main(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nueoro", description="Adapt textbooks for neurodivergent readers."
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="parse a file and show the cost estimate")
    s.add_argument("file")
    s.add_argument("--opt-in", action="store_true", help="allow use as training data")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("adapt", help="adapt a document with the LLM")
    s.add_argument("doc_id")
    s.add_argument("--provider", choices=["anthropic", "openai_compat", "fake"])
    s.set_defaults(func=cmd_adapt)

    s = sub.add_parser("render", help="write the reader HTML for a document")
    s.add_argument("doc_id")
    s.add_argument("--preset", default="autism", help="comma-separated: autism,adhd,dyslexia")
    s.add_argument("-o", "--output", default="out.html")
    s.set_defaults(func=cmd_render)

    s = sub.add_parser("list", help="list documents")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("delete", help="delete a document and its adaptations")
    s.add_argument("doc_id")
    s.set_defaults(func=cmd_delete)

    s = sub.add_parser("serve", help="run the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("eval", help="run the evaluation set")
    s.add_argument("--provider", choices=["anthropic", "openai_compat", "fake"])
    s.add_argument("--data", default="eval_data")
    s.add_argument("--out", default="eval_reports")
    s.add_argument("--limit", type=int, default=None, help="only the first N sections")
    s.add_argument("--export-review", action="store_true", help="also write the review CSV")
    s.set_defaults(func=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2
    except KeyError as e:
        print(f"not found: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
