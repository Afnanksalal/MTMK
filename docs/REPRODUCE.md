# Reproduce the benchmark

Start from a named commit so the code, configuration, and published results are identifiable. Run experiments from the repository root. Use a separate checkout if you need to compare regenerated outputs with the published files. The reference run used Ubuntu, Python 3.12, 4 vCPU, and 16 GB RAM.

## Inspect results without downloading data

Follow the [quick start](../README.md#quick-start). The repository contains [aggregate results](../results/), [v1 tables](RESULTS_TABLES.md), [v2 tables](RESULTS_V2_TABLES.md), and [figures](figures/). For example, regenerate the paired v2 plot from aggregate JSON:

```bash
.venv/bin/mtmk plots v2_vs_v1_accuracy
```

`make lint test` runs the data-free checks. Install the optional export dependencies for the export stages and TFLite tests:

```bash
uv pip install --python .venv/bin/python -e ".[dev,export]"
```

## Acquire and check data

Read the [manifest](../datasets/MANIFEST.md) and [audit](../datasets/AUDIT.md). Allow space for archives, extraction, and intermediate outputs in addition to the retained files. The full local dataset tree used about 144 GiB in the reference checkout. Individual datasets can be selected by name using `datasets/download_core.sh`.

```bash
make data
make data-extra
make check
```

`make data` includes the original data and the simulated-fault cohorts. `make data-extra` includes the expanded tasks and graded-fault cohorts. It needs access to DREAMT from PhysioNet and a local credential entry for `physionet.org`. See the [DREAMT card](datasets/dreamt.md) and [Wearanize+ card](datasets/wearanize.md) for the retained subsets. On a partially provisioned checkout, the global data check will report missing entries.

The acquisition scripts record download verification in `data/STATUS.txt`. `mtmk check-data` checks status and marker files, configured file counts, and incomplete downloads.

## Reproduce v1 and the added tasks

```bash
.venv/bin/mtmk build --workers 4
.venv/bin/mtmk run --workers 4 --threads 1
.venv/bin/mtmk aggregate
.venv/bin/mtmk reliability
.venv/bin/mtmk export
.venv/bin/mtmk pooling
.venv/bin/mtmk report
.venv/bin/mtmk plots
```

Pass task names to commands that accept them to reproduce a subset. `make all` builds, trains, aggregates, checks reference signals, exports, and generates tables and plots. `make multi` runs the added E1multi, E2multi, and E4fit comparisons and the pooling report. Pooling comparisons need completed runs for the base tasks E1 and E2.

Builds write `artifacts/processed/`; training writes `artifacts/runs/` and `artifacts/models/`. Aggregates and report outputs go under `results/` and `docs/`. The commands reuse completed files. Move the affected task's processed files, runs, models, and exports aside if you change its data, configuration, or training recipe.

## Reproduce the CCD v2 studies

Use the scored study's code revision. The tags `ccd2-prereg` and `ccd2-real-prereg` identify the frozen specifications. The [simulated-fault report](RESULTS_CCD2.md) and [graded-fault report](RESULTS_CCD2_REAL.md) document the scored runs and any deviations.

```bash
.venv/bin/mtmk build-confirm --workers 4
.venv/bin/mtmk ccd2-run --workers 3 --threads 1
.venv/bin/mtmk ccd2-real-build --workers 4
.venv/bin/mtmk ccd2-real-run --workers 2 --threads 1
```

These commands score using saved v1 models. In a reproduction checkout, preserve copies of `results/ccd2/score_hashes.json` and `results/ccd2_real/score_hashes.json` before running either hash command. Compare the regenerated hashes with the published manifests before joining labels if verifying byte-for-byte reproduction. Run `mtmk ccd2-hash` before `mtmk ccd2-eval` and `mtmk ccd2-real-hash` before `mtmk ccd2-real-eval` when recording a new run. The published hashes identify the original scores.

## Reproduce MTMK v2

Complete the v1 build and runs for paired evaluation, and build and score the CCD studies for the ECG confirmation inputs. With the export dependencies installed, run:

```bash
make v2 WORKERS=4 THREADS=1
```

The 12-task schedule spans 108 fold/seed jobs. Waveform tasks run serially to limit peak memory. The command aggregates paired results, runs TFLite parity and latency checks, scores the ECG confirmation cohorts, and generates reports and figures. It attempts independent post-training stages even if another stage fails.

To resume selected stages, use `mtmk v2-run`, `mtmk v2-aggregate`, or `mtmk v2-export` with task names, followed by `mtmk v2-confirm` and `mtmk v2-report` when their inputs are available. Completed jobs and caches are reused. If an experiment changes its recipe or inputs, move the affected task's `artifacts/runs_v2`, `artifacts/models_v2` (including fold caches), and `artifacts/export_v2` entries aside.

Export parity uses a 2e-6 absolute tolerance for classification and a 2e-5 absolute tolerance for regression. Physical-unit means and standard deviations also allow a 1e-6 relative tolerance. [Export results](../results/v2/export.json) record the observed errors and latency measurements.

Optional int8 PTQ on **all** frozen V2-Distill exports (fold 0 by default; needs `.[export]` and processed data):

```bash
.venv/bin/mtmk v2-ptq --fold 0              # every task
.venv/bin/mtmk v2-qat E1 ECG12 --fold 0     # optional; did not recover PTQ failures
.venv/bin/mtmk plots v2_int8_comparison
```

Results: [ptq_int8.json](../results/v2/ptq_int8.json), [write-up](research/ptq_int8.md). Keep int8 only for E2 / E2cap / E3 / E4; all other specialists stay float32 (D39).

Keep model binaries, checkpoints, dataset values, and row-level predictions local, including restricted DREAMT derivatives. The [decision log](DECISIONS.md#d34-all-models-exported-e1multi-stays-local) and [data card](datasets/dreamt.md) describe the project policy.

## Deploy shortlist (on-device package)

MTMK’s product is the [MoE package](MOE.md) over frozen V2-Distill TFLite specialists (D37), shipped as a verified bundle under `artifacts/deploy/` (D38). Full host path: [DEPLOY.md](DEPLOY.md) and [mobile/android/README.md](../mobile/android/README.md).

```bash
uv pip install --python .venv/bin/python -e ".[dev,export]"
.venv/bin/mtmk moe-train --fold 0 --seed 0
.venv/bin/mtmk moe-eval --fold 0 --seed 0
.venv/bin/mtmk deploy-export --fold 0 --seed 0     # artifacts/deploy/f0_s0/
.venv/bin/mtmk deploy-predict --synthetic
.venv/bin/mtmk deploy-predict --ecg path/to/ecg.npy
./mobile/android/scripts/copy_assets.sh
```

Ship set (default catalog; use `--research` only for offline research heads):

| Group | Specialists | Target |
|---|---|---|
| Sleep | E1, E1eeg | Sleep stages from wearable and PSG inputs |
| State and activity | E2, E2act, E2cap | Lab stress, dynamic vs static, four-class free-living behaviour — pin `task=` |
| Personal trends | E4, E4fit | Next-day forecasts in NHANES vs Fitbit/phone units |
| ECG | ECG12 | Normal-versus-abnormal ECG research label |

E1multi, E2multi, E3 and ECG1 are not exported to a deploy bundle. See the [v1](RESULTS.md) and [v2](RESULTS_V2.md) reports.
