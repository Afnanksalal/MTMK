PY ?= .venv/bin/python
MTMK ?= .venv/bin/mtmk
WORKERS ?= 4
THREADS ?= 1

.PHONY: install lint test test-all data data-extra check build run aggregate reliability export report all ccd2 multi ccd2-real plots v2 clean-runs

install:
	uv venv .venv && uv pip install --python $(PY) torch --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python $(PY) -e ".[dev,export]"

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

test:
	$(PY) -m pytest -m "not data and not export" -q

test-all:
	$(PY) -m pytest -q

data:
	./datasets/download_core.sh

# Datasets added on 2026-12-12 (docs/datasets/). DREAMT needs a signed DUA and a
# ~/.netrc entry for physionet.org. PhysioNet sets are queued one after another.
data-extra:
	./datasets/download_core.sh psgwatch lifesnaps stress-predict
	./datasets/physionet_queue.sh noise-holter cinc2011 dreamt bidsleep
	$(PY) datasets/wearanize_extract.py --jobs 3
	$(PY) -m mtmk.adapters.wearanize_scores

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

plots:
	$(MTMK) plots

all: check build run aggregate reliability export report plots

ccd2:
	$(MTMK) build-confirm --workers 4
	$(MTMK) ccd2-run --workers $(WORKERS) --threads $(THREADS)
	$(MTMK) ccd2-hash
	$(MTMK) ccd2-eval

MULTI ?= E1multi E2multi E4fit

multi:
	$(MTMK) build $(MULTI) --workers 4
	$(MTMK) run $(MULTI) --workers $(WORKERS) --threads $(THREADS)
	$(MTMK) aggregate $(MULTI)
	$(MTMK) pooling
	$(MTMK) report
	$(MTMK) plots

ccd2-real:
	$(MTMK) ccd2-real-build --workers 4
	$(MTMK) ccd2-real-run --workers $(WORKERS) --threads $(THREADS)
	$(MTMK) ccd2-real-hash
	$(MTMK) ccd2-real-eval

v2:
	$(MTMK) v2-all --workers $(WORKERS) --threads $(THREADS)

clean-runs:
	rm -rf artifacts/runs artifacts/models
