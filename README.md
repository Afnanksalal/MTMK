# MTMK

MTMK benchmarks selective prediction for wearable-sensor and ECG models. It measures prediction error when signals are missing, stale, or degraded, and how much error remains when a model defers its least confident predictions. The benchmark includes four wearable input contracts and two auxiliary ECG tasks. Its labels and results are for research.

## Benchmark results

| Study | Main finding |
|---|---|
| [MTMK v1](docs/RESULTS.md) | Coverage-conditioned deferral improved on mask-aware confidence in 1 of 47 Holm-corrected tests, performed worse in 6, and was inconclusive in 40. |
| [CCD v2, simulated faults](docs/RESULTS_CCD2.md) | The ECG deferral method met 3 of 4 pre-registered tests. The joint hypothesis was unsupported. |
| [CCD v2, graded faults](docs/RESULTS_CCD2_REAL.md) | The method met 1 of 3 pre-registered tests. The fraction of missing input values ranked unacceptable recordings better on CinC 2011. |
| [MTMK v2](docs/RESULTS_V2.md) | On paired evaluation data, the distilled student raised wearable sleep accuracy from 58.2% to 61.4% and PTB-XL accuracy from 83.3% to 85.7%. These are exploratory comparisons. |

MTMK v2 compares compact students with high-capacity teachers and the frozen v1 baseline. The 12 local TFLite exports use 51,875–73,362 parameters each and ran at 0.038–1.251 ms median latency per window on one CPU thread on the reference host. See the [paired tables](docs/RESULTS_V2_TABLES.md) and the [12-task model progression chart](docs/figures/v2_model_progression.png).

![Paired accuracy changes between MTMK v1 and v2](docs/figures/v2_vs_v1_accuracy.png)

## Quick start

From the repository root, use Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and GNU Make. The reference benchmark used Python 3.12 on Linux.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"
make lint test
.venv/bin/mtmk --help
```

Tests above run without datasets or the TFLite export toolchain. Follow the [reproduction guide](docs/REPRODUCE.md) for downloads, task runs, confirmation studies, and exports. Use the [dataset manifest](datasets/MANIFEST.md) to check access, storage, and licences before downloading.

## Tasks

| Task | Input | Target | Datasets |
|---|---|---|---|
| E1 | `[120, 8]` wearable features | Four sleep stages | SleepAccel, HMC |
| E1eeg | `[120, 8]` PSG features | Four sleep stages | Sleep-EDF cassette, telemetry external |
| E1multi | Same as E1 | Four sleep stages | SleepAccel, HMC, DREAMT, Wearanize+, with PSGWatch and BIDSleep external |
| E2 | `[24, 7]` wearable features | Lab stress vs non-stress | WESAD, wearable-device stress |
| E2multi | Same as E2 | Lab stress vs non-stress | E2 datasets and Stress-Predict |
| E2act | `[24, 7]` wearable features | Dynamic vs static activity | PPG-DaLiA |
| E2cap | `[24, 7]` wearable features | Sleep, sedentary, light, or moderate-to-vigorous activity | CAPTURE-24 |
| E3 | `[30, 1]` daily activity score | Adult HbA1c group at the 5.7% threshold | NHANES 2011–2014 |
| E4 | `[168, 6]` hourly features | Next-day channel means | NHANES 2011–2014 |
| E4fit | Same shape as E4, Fitbit units | Next-day channel means | LifeSnaps |
| ECG1 | `[900, 1]` waveform | Normal, AF, other, or noisy | CinC 2017 |
| ECG12 | `[1000, 12]` waveform | Normal vs abnormal ECG label | PTB-XL |

The pipeline represents missing values with NaN and an explicit mask. Evaluation uses subject-grouped splits and paired sensor-loss scenarios. The [design](docs/DESIGN.md) describes the tensor contracts, and the [methods](docs/METHODS.md) describe processing, training, and statistical analysis.

## Repository guide

- [Contributing](CONTRIBUTING.md) covers development, issue reports, and dataset adapters.
- [Results JSON](results/) contains published aggregate metrics. Generated tables and plots live under [docs](docs/).
- [Configurations](configs/) define datasets, channels, tasks, and evaluation settings. The implementation lives in [src/mtmk](src/mtmk/).
- [Dataset audit](datasets/AUDIT.md) records acquired files, verification, labels, and restrictions. [Dataset cards](docs/datasets/README.md) cover the added cohorts.
- [Study protocols](docs/PREREGISTRATION_CCD2.md), the [graded-fault protocol](docs/PREREGISTRATION_CCD2_REAL.md), and the [decision log](docs/DECISIONS.md) record the study design and its changes.

## Licence and citation

The code is [MIT-licensed](LICENSE). Datasets retain their own terms, including non-commercial research restrictions for WESAD and PPG-DaLiA and credentialed access for DREAMT. Raw data, row-level outputs, checkpoints, and exported models are generated or stored locally. See the [dataset audit](datasets/AUDIT.md).

Cite the software using [CITATION.cff](CITATION.cff) and cite each data source you use.
