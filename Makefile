.PHONY: check lint fmt test test-all
UV ?= uv

check: lint test

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

fmt:
	$(UV) run ruff check --fix src tests
	$(UV) run ruff format src tests

test:
	$(UV) run pytest -m "not slow"

test-all:
	$(UV) run pytest
