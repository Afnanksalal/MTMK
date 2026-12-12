PY ?= .venv/bin/python
MTMK ?= .venv/bin/mtmk
WORKERS ?= 4
THREADS ?= 1

.PHONY: install lint test test-all data check build run aggregate reliability export report all clean-runs

install:
	uv venv .venv && uv pip install --python $(PY) torch --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python $(PY) -e ".[dev,export]"

lint:
	.venv/bin/ruff check src tests

test:
	$(PY) -m pytest -m "not data and not export" -q

test-all:
	$(PY) -m pytest -q

data:
	./datasets/download_core.sh

check:
	$(MTMK) check-data

build:
	$(MTMK) build --workers 4

run:
	$(MTMK) run --workers $(WORKERS) --threads $(THREADS)

aggregate:
	$(MTMK) aggregate

reliability:
	$(MTMK) reliability

export:
	$(MTMK) export

report:
	$(MTMK) report

all: check build run aggregate reliability export report

clean-runs:
	rm -rf artifacts/runs artifacts/models
