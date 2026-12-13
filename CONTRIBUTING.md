# Contributing

## Workflow

1. `make install`, then `make lint test` before every commit. CI also runs `ruff check .` and `ruff format --check .` over the whole repository, so run those too.
2. Keep configuration in `configs/`; code reads channel order, units, ranges, windows and protocol from there.
3. Never impute in an adapter. Missing is NaN; the mask is derived from it.
4. A change to an adapter or a config invalidates the task's build and runs: rebuild and delete `artifacts/runs/<task>`.

## Adding a dataset

A dataset gets a role first (train, external shift test, or confirmation set) and a task that uses it; decide both before writing code. New training sets enter as new tasks so earlier results stay reproducible (D25).

1. **Adapter.** Write `src/mtmk/adapters/<name>.py` exposing `NAME`, `subjects()` and `samples(task, subject)`; optional `subject_label(task, subject)` for label-stratified folds and `split_of(subject)` for fixed splits. Register it with one line in `_MODULES` in `src/mtmk/adapters/__init__.py`. Assert units on real data (for accelerometers, `binning.check_g`), never impute, and document every dataset-specific rule in the module docstring.
2. **Config.** Add an entry to `configs/datasets.json` (path, licence, checksum text, role, `expect` file-count globs that `mtmk check-data` verifies). Add the dataset to a task in `configs/tasks.json` (`datasets`, or `external`). If it uses units the registry does not know, add alt units to `configs/schema.json` and name them in the task's `units`. Declare new Python dependencies in `pyproject.toml`.
3. **Data card.** Write `docs/datasets/<name>.md`: source and licence, what was downloaded and skipped, layout, time base, channel and label mapping, and coverage measured on the real files. State the licence limits (see D28 for restricted data).
4. **Tests.** Add `tests/test_adapter_<name>.py` with unit tests on small fixtures written to `tmp_path` (no real data, no restricted values), plus one test marked `@pytest.mark.data` that runs on the real files and skips when `data/<name>` is absent.
5. **Download.** Add a `download_<name>` function to `datasets/download_core.sh` (names use underscores for dashes; verify against the publisher checksum when there is one, write the `.verified` marker and a status line), or an extractor script in `datasets/` for sets that are reduced while downloading (`datasets/wearanize_extract.py`). PhysioNet sets go through `datasets/fetch_one.sh` and `datasets/physionet_queue.sh`. Keep `bash -n datasets/download_core.sh` passing.
6. **Audit and inventory.** Add a row to the "Additions" table in `datasets/AUDIT.md` (role, what was fetched, checksum result) and a row to `datasets/MANIFEST.md` (role, URL, access, licence, size). Record any decision with its reason in `docs/DECISIONS.md`.
7. **Check.** `.venv/bin/mtmk check-data` reads `ok` for the new entry, and `make lint test`, `ruff check .` and `ruff format --check .` pass. An adapter or config change invalidates the task's build and runs (workflow step 4).

## Style

Ruff (`pyproject.toml`), line length 120, type hints on public functions, docstrings that state the rule and its reason. Tests that need data carry `@pytest.mark.data`.
