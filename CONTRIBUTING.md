# Contributing

## Workflow

1. `make install`, then `make lint test` before every commit.
2. Keep configuration in `configs/`; code reads channel order, units, ranges, windows and protocol from there.
3. Never impute in an adapter. Missing is NaN; the mask is derived from it.
4. A change to an adapter or a config invalidates the task's build and runs: rebuild and delete `artifacts/runs/<task>`.

## Adding a dataset

1. Add a download step to `datasets/download_core.sh` (with checksum verification if the publisher provides one) and an entry with expected file counts to `configs/datasets.json`.
2. Write `src/mtmk/adapters/<name>.py` exposing `NAME`, `subjects()` and `samples(task, subject)`; optional `subject_label(task, subject)` for label-stratified folds and `split_of(subject)` for fixed splits. Register it in `adapters/__init__.py`.
3. Assert units on real data (for accelerometers, `binning.check_g`). Document every dataset-specific rule in the module docstring.
4. Add the dataset to a task in `configs/tasks.json` and a case to `tests/test_adapters.py`.
5. Update `datasets/AUDIT.md` with what the data really contains.

## Style

Ruff (`pyproject.toml`), line length 120, type hints on public functions, docstrings that state the rule and its reason. Tests that need data carry `@pytest.mark.data`.
