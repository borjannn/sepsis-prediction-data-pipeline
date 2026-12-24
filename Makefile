# One command per stage. The data pipeline has to run first (docs/SETUP.md).
PY := .venv/bin/python
MINING := $(PY) -m sepsis_mining
NOTEBOOKS := $(wildcard notebooks/*.py)

.PHONY: help setup test features eda simulate fit report bayes splits validate test-run \
        notebooks paper all

help: ## this list
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | expand -t 14

setup: ## install Python 3.14 and all dependencies
	uv sync --extra dev --extra mining
	$(PY) -m ipykernel install --sys-prefix --name sepsis --display-name sepsis

test: ## linting and unit tests
	.venv/bin/ruff check src tests paper
	.venv/bin/pytest -q

features: ## analysis table and feature dictionary
	$(MINING) features

eda: ## exploration of training patients, variable dictionary
	$(MINING) eda

simulate: ## rehearsal on synthetic data (acceptance gate)
	$(MINING) simulate

fit: ## fit all models on training patients
	$(MINING) fit

report: ## coefficient tables, sensitivity checks, figures
	$(MINING) report

bayes: ## Bayesian hazard model
	$(MINING) bayes

splits: ## row split against patient split
	$(MINING) splits

validate: ## choose thresholds and compare models on validation patients
	$(MINING) validate

test-run: ## score the test patients (locked, needs final: true)
	$(MINING) test

notebooks: ## execute the notebooks from their .py source
	$(PY) -m jupytext --to notebook --execute $(NOTEBOOKS)

paper: ## build paper and slides
	$(PY) paper/build.py

all: features eda simulate fit report bayes splits validate ## everything but the test run
