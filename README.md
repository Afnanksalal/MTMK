# MTMK

Selective prediction and coverage-conditioned deferral for lightweight wearable models under sensor missingness, studied on public data only.

Wearables lose channels all the time: a watch slips, a battery dies, a lead comes off. A small on-device model then has to decide which of its outputs to trust. MTMK measures how lightweight temporal models behave when channels go missing, and whether a deferral rule conditioned on input coverage picks the right predictions to keep better than imputation, mask-aware training, temperature scaling, MC dropout or deep ensembles.

No product framing, no diagnostic claims. Labels such as lab stress, activity class or HbA1c group are proxies and are named as such.

## Results at a glance

Twelve tasks, 16 public datasets for modelling, 2 for signal validation and 5 untouched confirmation sets (3 with simulated faults, 2 with graded real faults), 5-fold subject cross-validation, subject-level bootstrap CIs.

- **CCD v1, coverage-conditioned deferral, does not beat the mask-aware model's own confidence.** Over 47 pre-specified tests (Holm-corrected) it was better in 1, worse in 6 and not different in 40. Validation sets with few errors let the deferral model fit noise.
- **CCD v2, a shift-aware deferral score, passes 3 of 4 pre-registered tests on two untouched 12-lead ECG sites** (55,442 recordings): selective risk (AURC) under stale values falls by 0.074 (Chapman/Ningbo) and 0.014 (Georgia), and under lead-I-only input by 0.058 (Chapman/Ningbo); at Georgia under lead I it is worse by 0.010, so the full hypothesis is not supported. Its fault detector also found dead leads in 3.4 percent of the "clean" Chinese recordings, which the mask-aware model got wrong 54 percent of the time. Frozen before any confirmation data were touched: [`docs/PREREGISTRATION_CCD2.md`](docs/PREREGISTRATION_CCD2.md), results in [`docs/RESULTS_CCD2.md`](docs/RESULTS_CCD2.md).
- **On real sensor faults, CCD v2 passes 1 of 3 pre-registered tests.** On phone-recorded 12-lead ECG with graders' acceptability labels (CinC 2011), it ranks unacceptable recordings first (AUROC 0.72 against 0.49 for the model's confidence), but a plain count of missing values does better (0.86). On Holter recordings with expert noise grades it adds nothing. It guards against dead and flat leads, not additive noise: [`docs/RESULTS_CCD2_REAL.md`](docs/RESULTS_CCD2_REAL.md).
- **More training data helped the smallest wrist sleep set.** Pooling DREAMT and Wearanize+ into sleep staging (E1multi, 370 people) raised SleepAccel accuracy by 4.4 points [1.9, 7.2] on identical windows and left HMC unchanged. On unseen cohorts (PSGWatch, BIDSleep) accuracy is 63 and 56 percent. Stress-Predict pooled into E2 did not help WESAD or wearable-stress.
- **Mask-aware training beats zero-fill** under channel and block loss on sleep, stress and activity tasks.
- **Mask-aware models break on inputs they never saw:** a single ECG lead or stale values reported as fresh drop accuracy from 83 to 64 percent (PTB-XL, lead I) and from 75 to 47 percent (CinC, stale), while zero-fill degrades gracefully.
- **Deep ensembles were the best selectors** where trained; MC dropout tracks C at no training cost.
- Signal pipeline: MIT-BIH R-peaks Se 99.47 percent / PPV 99.53 percent; BIDMC HR from PPG within 0.47 bpm of ECG.
- Deployable TFLite models for all 12 tasks, 109 to 275 KB, PyTorch parity within 1.5e-5 (1.5e-6 for the classifiers), median latency under 1 ms on one CPU thread.

![CCD v2 primary tests on simulated faults](docs/figures/ccd2_primary.png)

![CCD v2 on real sensor faults](docs/figures/ccd2_real_faults.png)

Figures are drawn from `results/*.json` by `mtmk plots` (all of them: [`docs/figures/`](docs/figures/)).

Findings and limits: [`docs/RESULTS.md`](docs/RESULTS.md). Every number with 95% CIs: [`docs/RESULTS_TABLES.md`](docs/RESULTS_TABLES.md), generated from `results/*.json`.

## What is in here

| Path | Contents |
|---|---|
| `src/mtmk/` | Package: adapters, signal processing, windows, splits, missingness scenarios, models, training, selective methods, statistics, export, CLI |
| `configs/schema.json` | Channel registry (units, ranges, quantisation) and tensor contracts |
| `configs/tasks.json` | Tasks: datasets, windows, protocol, scenarios, model and training settings |
| `configs/datasets.json` | Dataset locations, licences, expected file counts |
| `datasets/` | Download script with checksum verification, manifest, data audit |
| `docs/` | Design, methods, decisions, reproduction guide, results |
| `results/` | Result JSON (committed): metrics, CIs, paired tests, signal validation, export checks |
| `tests/` | Unit tests (no data) and integration tests (real data) |

## Quick start

```bash
uv venv .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev,export]"   # dev includes matplotlib for mtmk plots
make test                       # unit tests, no data needed

./datasets/download_core.sh     # about 85 GB, resumable, checksum-verified
make all                        # check, build, run, aggregate, reliability, export, report, plots
make ccd2                       # CCD v2 study: confirmation builds, scoring, hashes, evaluation

make data-extra                 # datasets added 2026-12-12 (DREAMT needs a signed DUA)
make multi                      # E1multi, E2multi, E4fit: build, run, aggregate, pooling, report
make ccd2-real                  # CCD v2 on real sensor faults
```

Details, run times and what each step writes: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Tasks

| Task | Input | Label | Data |
|---|---|---|---|
| E1 | `[120, 8]` 5-min wearable channels | sleep stage (4 classes, PSG) | SleepAccel, HMC |
| E1eeg | `[120, 8]` EEG band powers, EMG, respiration | sleep stage | Sleep-EDF (telemetry as external set) |
| E2 | `[24, 7]` E4 wrist channels | lab stress vs non-stress | WESAD, PhysioNet wearable-device stress |
| E2act | `[24, 7]` | dynamic vs static activity | PPG-DaLiA |
| E2cap | `[24, 7]` | sleep, sedentary, light, MVPA (diary) | CAPTURE-24 |
| E3 | `[30, 1]` daily activity score | HbA1c >= 5.7% (adults) | NHANES 2011-2014 |
| E4 | `[168, 6]` hourly | next-day channel means | NHANES 2011-2014 |
| ECG12 | `[1000, 12]` 100 Hz | normal vs abnormal ECG | PTB-XL |
| ECG1 | `[900, 1]` 100 Hz | normal, AF, other, noisy | CinC 2017 |
| E1multi | as E1 | sleep stage (PSG) | SleepAccel, HMC, DREAMT, Wearanize+; external: PSGWatch, BIDSleep |
| E2multi | as E2 | lab stress vs baseline | WESAD, wearable-device stress, Stress-Predict |
| E4fit | as E4, Fitbit units | next-day channel means | LifeSnaps |

The last three tasks pool datasets added on 2026-12-12 and leave the original tasks and their results untouched (D25). Noise Holter and CinC 2011 set A are real-fault confirmation sets for CCD v2. Data cards: [`docs/datasets/`](docs/datasets/).

Missingness scenarios: random channel loss (75, 50, 25 percent kept), a contiguous block gap, stale values reported as fresh, quantisation, and for ECG12 limb-leads-only and lead-I-only. Every scenario is seeded by name, so all methods see identical inputs.

## Methods compared

Zero-fill (A), median-fill (B), mask-aware (C), C with temperature scaling, a channel-presence gate, MC dropout, deep ensembles, a SelectiveNet head (CCD-SN), and CCD: a deferral model fitted on validation subjects that predicts whether C is right from C's output and the input's coverage. All models are causal TCNs under 100k parameters, exported to TFLite with the deferral model in the same graph.

## Licences

Code: MIT (`LICENSE`). Data: each dataset keeps its own licence (`datasets/AUDIT.md`). WESAD and PPG-DaLiA allow non-commercial research use, which covers this work. DREAMT is credentialed (PhysioNet Restricted Health Data License 1.5.0): get your own access, and never publish its values or per-subject results (D28). No data are redistributed in this repository. Cite every dataset you use; `CITATION.cff` covers the software.

## Documentation

- [`docs/DESIGN.md`](docs/DESIGN.md): schema, contracts, tasks, scenarios, evaluation design.
- [`docs/METHODS.md`](docs/METHODS.md): every processing rule and model detail.
- [`docs/DECISIONS.md`](docs/DECISIONS.md): decisions with reasons and consequences.
- [`docs/PREREGISTRATION_CCD2.md`](docs/PREREGISTRATION_CCD2.md) and [`docs/RESULTS_CCD2.md`](docs/RESULTS_CCD2.md): the pre-registered CCD v2 confirmation study.
- [`docs/research/`](docs/research/): the four independent reviews that diagnosed v1 and shaped v2.
- [`docs/PREREGISTRATION_CCD2_REAL.md`](docs/PREREGISTRATION_CCD2_REAL.md) and [`docs/RESULTS_CCD2_REAL.md`](docs/RESULTS_CCD2_REAL.md): CCD v2 on real sensor faults.
- [`docs/datasets/`](docs/datasets/): data cards for the datasets added on 2026-12-12.
- [`datasets/AUDIT.md`](datasets/AUDIT.md): what each dataset really contains.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): workflow and how to add a dataset.


## MTMK v2 dual track

The v2 benchmark compares high-capacity teachers with distilled edge models
under the same subject splits and missingness draws as v1. See the
[methods](docs/METHODS.md) and [reproduction commands](docs/REPRODUCE.md).
