.PHONY: check lint types imports test test-docling test-server audit advisories fmt

check: lint types imports test

fmt:
	uv run ruff format src tests scripts
	uv run ruff check --fix src tests scripts

lint:
	uv run ruff format --check src tests scripts
	uv run ruff check src tests scripts

types:
	uv run basedpyright

imports:
	uv run lint-imports

test:
	uv run pytest --cov --cov-report=term

test-docling:
	uv run pytest -m docling

test-server:
	uv run pytest -m server

audit:
	uv run python scripts/audit_licenses.py

advisories:
	uv run python scripts/audit_advisories.py
