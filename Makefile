# One command per stage. The data pipeline has to run first (sepsis run-all).
PY := .venv/bin/python
MINING := $(PY) -m sepsis_mining

.PHONY: help setup test features simulate

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | expand -t 14

setup: ## Python 3.14 environment with all dependencies
	uv sync --extra dev --extra mining

test: ## unit tests and linting
	.venv/bin/ruff check src tests
	.venv/bin/pytest -q

features: ## analysis table and feature dictionary
	$(MINING) features

simulate: ## rehearsal on synthetic data (acceptance gate)
	$(MINING) simulate
