# Reproducing the results

Hardware used: 4 vCPU, 16 GB RAM, no GPU, Ubuntu, Python 3.12. Every random choice is seeded (splits 1337, inner validation 1337 + 1000 + fold, scenario draws by name, model seeds in `configs/tasks.json`, bootstrap 7).

## 1. Environment

```bash
uv venv .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev,export]"
```

Use the CPU build of PyTorch. The CUDA build works but was about 3 times slower per step on this CPU-only host.

## 2. Data (about 85 GB on disk)

```bash
./datasets/download_core.sh          # resumable; verifies PhysioNet SHA256SUMS where published
.venv/bin/mtmk check-data            # every line must read ok
```

`data/STATUS.txt` holds one line per dataset with its size and checksum result. `datasets/AUDIT.md` lists what each dataset really contains.

## 3. Pipeline

```bash
.venv/bin/mtmk build --workers 4         # artifacts/processed/<task>.npz, manifest, build log
.venv/bin/mtmk run --workers 4           # artifacts/runs/<task>/f<fold>_s<seed>.npz (resumable)
.venv/bin/mtmk aggregate                 # results/<task>.json, results/primary_family.json
.venv/bin/mtmk reliability               # results/reliability.json
.venv/bin/mtmk export                    # artifacts/export/<task>/, results/export.json
.venv/bin/mtmk report                    # docs/RESULTS_TABLES.md
.venv/bin/mtmk plots                     # docs/figures/*.png, drawn from results/*.json only
```

`make all` runs the same sequence. `mtmk run` skips jobs whose output already exists, so an interrupted run resumes. Delete `artifacts/runs/<task>` after changing a task's data or configuration.

Approximate single-thread job times on the reference host: E2 and E2act 1 minute, E3 and E4 10 minutes, E1 and E1eeg 7 to 18 minutes, E2cap 15 minutes, ECG1 20 minutes, ECG12 about an hour. A full run takes several hours with 4 workers.

## 4. CCD v2 confirmation study

```bash
git checkout ccd2-prereg                 # the frozen specification (later commits add only fixes, see deviations)
.venv/bin/mtmk build-confirm             # Georgia, ecg-arrhythmia, UCDDB; labels in separate files
.venv/bin/mtmk ccd2-run --workers 3      # scores from the saved models; no retraining (about 10 CPU-hours per ECG12 seed)
.venv/bin/mtmk ccd2-hash                 # compare with results/ccd2/score_hashes.json
.venv/bin/mtmk ccd2-eval                 # joins labels, primary tests, docs/RESULTS_CCD2_TABLES.md
```

## 4b. Datasets added on 2026-12-12

```bash
make data-extra                          # PSGWatch, LifeSnaps, Stress-Predict, then PhysioNet sets one at a time, then Wearanize+
make multi                               # E1multi, E2multi, E4fit; results/pooling.json compares pooled and base models
```

DREAMT needs a signed PhysioNet data-use agreement and a `~/.netrc` entry for physionet.org; the data must not be redistributed (D28). physionet.org caps throughput at about 330 KB/s per host, so DREAMT (14 GB) and BIDSleep (6 GB) take most of a day. Run long downloads outside your terminal session, for example `systemd-run --user --unit=mtmk-dl --working-directory=$PWD datasets/physionet_queue.sh dreamt bidsleep`; jobs started with `nohup` from a session that closes are killed with it. Wearanize+ nights are verified and reduced one at a time (0.5 GB kept of 35 GB, D27).

## 4c. CCD v2 on real sensor faults

```bash
git checkout ccd2-real-prereg            # the frozen specification
.venv/bin/mtmk ccd2-real-build           # Noise Holter (ECG1), CinC 2011 set A (ECG12); grades in separate files
.venv/bin/mtmk ccd2-real-run --workers 2 # about 10 minutes per ECG1 fold model, 3 minutes per ECG12 seed
.venv/bin/mtmk ccd2-real-hash            # compare with results/ccd2_real/score_hashes.json
.venv/bin/mtmk ccd2-real-eval            # refuses changed score files; docs/RESULTS_CCD2_REAL_TABLES.md
```

## 5. Tests

```bash
make lint
make test        # unit tests, no data needed (CI runs these)
make test-all    # adds integration tests on the real data and the MIT-BIH detector check
```

## 6. What is checked automatically

- Tensor contracts, forbidden heads, unit registry and task configs (`tests/test_schema_config.py`).
- No subject in two of train, validation, test and external sets (asserted in `data.fold_index` and tested on every built task).
- Scenarios only remove observations (except `stale`), are paired by name, and keep the right number of channels.
- Every model is under 100k parameters and causal.
- Signal functions against known inputs, the MIT-BIH detector level, and E4 crop alignment.
- TFLite parity with PyTorch (`results/export.json`).

## MTMK v2 dual-track benchmark

After the v1 processed inputs and runs are on disk, install the export
dependencies and run `make v2`. This runs the configured folds and seeds,
compares identical held-out windows, converts the edge students to TFLite,
evaluates ECG confirmation cohorts and generates tables and figures. The
waveform jobs run individually to keep peak memory within the CPU host's
budget. A rerun resumes from finished fold/seed results and teacher checkpoints.

Use `mtmk v2-run`, `mtmk v2-aggregate`, and `mtmk v2-export` with task names
to reproduce individual steps. The confirmation step requires the frozen
ECG score files and the corresponding processed confirmation inputs.
Keep E1multi model artifacts local under D34.

The combined run reports all failed post-training stages after trying the
independent stages. Resume checkpoints are scoped to one data and training
recipe. Before changing either, move the affected task's `artifacts/runs_v2`
and `artifacts/models_v2` directories, including its fold caches, out of those
locations.

For v2 TFLite parity, classification outputs use a 2e-6 absolute tolerance.
Regression outputs use a 2e-5 absolute tolerance. The physical-unit mean and
standard deviation also allow a 1e-6 relative tolerance for float32 differences
that grow with output magnitude. Export reports record the tolerances and
observed maximum differences.
