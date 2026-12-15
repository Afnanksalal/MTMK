# Contributing to MTMK

## Set up and test

Follow the [quick start](README.md#quick-start), then run `make lint test` from the repository root. This runs Ruff and the same data-free test selection as CI. Run `make test-all` with the dependencies and datasets for any integration or TFLite checks affected by the change. Dataset-dependent tests skip when their inputs are absent.

Open an issue with the commit, environment, command, and a minimal reproduction. For benchmark differences, include the task, fold, seed, scenario, and expected and observed aggregate metrics. Keep credentials, restricted data, predictions, and model binaries out of issues and pull requests. For changes to a published benchmark, describe which comparisons change and how to reproduce them.

## Change the pipeline

- Keep task settings, units, and input contracts in [configs](configs/). Adapters emit NaN for missing values. The pipeline derives the mask from them.
- Fit preprocessing on training subjects and keep subjects disjoint across train, validation, test, and external sets. Check evaluation parity when changing preprocessing, splits, or scenario draws.
- Build modified tasks in a separate checkout or move their processed inputs and affected run, model, and export caches aside before rerunning. Resume commands reuse completed files. See the [reproduction guide](docs/REPRODUCE.md).
- Use Ruff, type public functions, and document signal-processing assumptions where the code applies them. Tests should use small local fixtures. Mark tests that use real dataset files with `@pytest.mark.data` and TFLite tests with `@pytest.mark.export`.
- On-device package code lives in [src/mtmk/moe](src/mtmk/moe/) (gates) and [src/mtmk/deploy](src/mtmk/deploy/) (bundle, runtime, ingest). Keep the Android slot map in sync with `health_connect_map.py` (`SYNC WITH` comments). Ship set defaults; research heads stay behind `--research` and out of `deploy-export` (D37/D38). See [DEPLOY.md](docs/DEPLOY.md).

## Add a dataset

1. Specify its role, target task, licence, and access requirements. For a change in training data, add a task so published comparisons remain reproducible. See [decision D25](docs/DECISIONS.md#d25-new-datasets-enter-as-new-tasks).
2. Implement and register an adapter in [src/mtmk/adapters](src/mtmk/adapters/). Expose `NAME`, `subjects()`, and `samples(task, subject)`. Use `subject_label(task, subject)` or `split_of(subject)` when the protocol requires label-stratified folds or fixed splits. Check source units before conversion.
3. Register the dataset, expected files, and task assignment in [configs](configs/). Add alternate units to the schema when needed. Declare added dependencies in [pyproject.toml](pyproject.toml).
4. Add acquisition or reduction instructions in [datasets](datasets/). Verify publisher checksums when available, and document any subset or reduction. Record files, labels, coverage, and publishing restrictions in the [audit](datasets/AUDIT.md) and a [data card](docs/datasets/).
5. Run `.venv/bin/mtmk check-data` and `make lint test`. Exercise the adapter against a small fixture and its real source data. Report the verified file counts and coverage as aggregates.
