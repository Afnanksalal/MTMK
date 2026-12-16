# MTMK

MTMK is an **on-device inference package** for wearables and ECG: stream → windows + masks → tiny MoE gates → frozen V2-Distill specialists → predictions (sleep, state/activity, personal trends, ECG). Edge budget stays under 100k parameters and 10 ms per window per specialist (D2). Gates add a few hundred parameters; experts stay frozen TFLite students. The first host is an Android app that reads Health Connect and an ECG file.

What you deploy is one MoE package over the ship-set specialists ([MOE.md](docs/MOE.md), [DEPLOY.md](docs/DEPLOY.md), [D37](docs/DECISIONS.md#d37-product-is-the-on-device-package-not-a-benchmark) / [D38](docs/DECISIONS.md#d38-deploy-bundle-format-android-first-host-health-connect-ingest)). Historical study tables below are how those specialists were trained and checked — not the product.

## Deploy path

| Piece | Status |
|---|---|
| V2-Distill TFLite specialists | Built (`artifacts/export_v2/`, ship view `artifacts/deploy_v2/`) |
| MoE gates (ship set by default) | Built — `mtmk moe-train` / `moe-eval` |
| Deploy bundle (TFLite + ONNX) | Built — `mtmk deploy-export` → `artifacts/deploy/f<fold>_s<seed>/` |
| Python reference runtime | Built — `mtmk deploy-predict` |
| Wearable + ECG ingest | Built — `src/mtmk/deploy/ingest/` |
| Android app (LiteRT + Health Connect) | Built — `mobile/android/` (`com.mtmk.deploy`) |

Ship set: sleep **E1** / **E1eeg**, state **E2** / **E2act** / **E2cap**, trends **E4** / **E4fit**, ECG **ECG12**. E1multi, E2multi, E3, ECG1 stay offline research heads (`--research`; D28/D34).

```bash
.venv/bin/mtmk moe-train --fold 0 --seed 0
.venv/bin/mtmk deploy-export --fold 0 --seed 0
.venv/bin/mtmk deploy-predict --synthetic
./mobile/android/scripts/copy_assets.sh
# On a host with JDK 17 + Android SDK 35:
cd mobile/android && ./gradlew installDebug   # see mobile/android/README.md
```

## Validation evidence (not the product)

| Study | Main finding |
|---|---|
| [MTMK v1](docs/RESULTS.md) | Coverage-conditioned deferral improved on mask-aware confidence in 1 of 47 Holm-corrected tests, performed worse in 6, and was inconclusive in 40. |
| [CCD v2, simulated faults](docs/RESULTS_CCD2.md) | The ECG deferral method met 3 of 4 pre-registered tests. The joint hypothesis was unsupported. |
| [CCD v2, graded faults](docs/RESULTS_CCD2_REAL.md) | The method met 1 of 3 pre-registered tests. The fraction of missing input values ranked unacceptable recordings better on CinC 2011. |
| [MTMK v2](docs/RESULTS_V2.md) | Distilled students: wearable sleep 58.2%→61.4%, PTB-XL 83.3%→85.7% (exploratory paired). |

TFLite students: 51,875–73,362 parameters; 0.038–1.251 ms median latency per window on one CPU thread (reference host). Specialists default to **float32**; int8 PTQ is kept only for lab stress / free-living behaviour / HbA1c risk / next-day NHANES trends after the fold-0 bake-off ([comparison](docs/figures/v2_int8_comparison.png), [note](docs/research/ptq_int8.md)). [Paired tables](docs/RESULTS_V2_TABLES.md), [edge specs by group](docs/figures/v2_edge_specs.png), [group rollup](docs/figures/v2_edge_by_group.png), [accuracy by group](docs/figures/v2_accuracy_by_group.png), [progression chart](docs/figures/v2_model_progression.png).

![Edge params, size, and latency by MoE group](docs/figures/v2_edge_specs.png)

![Full-coverage accuracy / MAE by MoE group](docs/figures/v2_accuracy_by_group.png)

![Int8 PTQ bake-off across all 12 tasks](docs/figures/v2_int8_comparison.png)

![Paired accuracy changes between MTMK v1 and v2](docs/figures/v2_vs_v1_accuracy.png)

## Quick start

From the repository root, use Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and GNU Make. The reference environment used Python 3.12 on Linux.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"
make lint test
.venv/bin/mtmk --help
```

For TFLite/ONNX export and deploy parity checks, also install `.[export]` (TensorFlow, LiteRT, ONNX, ONNX Runtime). Tests above run without datasets or the export toolchain. Follow the [reproduction guide](docs/REPRODUCE.md) for downloads, task runs, confirmation studies, and exports. Use the [dataset manifest](datasets/MANIFEST.md) to check access, storage, and licences before downloading.

## Tasks

| Task | Id | Input | Target | Datasets | Ship |
|---|---|---|---|---|---|
| Wearable sleep staging | E1 | `[120, 8]` wearable features | Four sleep stages | SleepAccel, HMC | yes |
| EEG sleep staging | E1eeg | `[120, 8]` PSG features | Four sleep stages | Sleep-EDF cassette, telemetry external | yes |
| Multi-cohort sleep staging | E1multi | Same as E1 | Four sleep stages | SleepAccel, HMC, DREAMT, Wearanize+, with PSGWatch and BIDSleep external | research |
| Lab stress detection | E2 | `[24, 7]` wearable features | Lab stress vs non-stress | WESAD, wearable-device stress | yes |
| Multi-cohort stress detection | E2multi | Same as E2 | Lab stress vs non-stress | E2 datasets and Stress-Predict | research |
| Dynamic vs static activity | E2act | `[24, 7]` wearable features | Dynamic vs static activity | PPG-DaLiA | yes |
| Free-living behaviour | E2cap | `[24, 7]` wearable features | Sleep, sedentary, light, or moderate-to-vigorous activity | CAPTURE-24 | yes |
| HbA1c risk from activity | E3 | `[30, 1]` daily activity score | Adult HbA1c group at the 5.7% threshold | NHANES 2011–2014 | research |
| Next-day wearable trends | E4 | `[168, 6]` hourly features | Next-day channel means | NHANES 2011–2014 | yes |
| Next-day Fitbit trends | E4fit | Same shape as E4, Fitbit units | Next-day channel means | LifeSnaps | yes |
| Single-lead ECG rhythm | ECG1 | `[900, 1]` waveform | Normal, AF, other, or noisy | CinC 2017 | research |
| 12-lead ECG abnormal | ECG12 | `[1000, 12]` waveform | Normal vs abnormal ECG label | PTB-XL | yes |

The pipeline represents missing values with NaN and an explicit mask. Evaluation uses subject-grouped splits and paired sensor-loss scenarios. The [design](docs/DESIGN.md) describes the tensor contracts, and the [methods](docs/METHODS.md) describe processing, training, and statistical analysis.

## Repository guide

- [Deploy](docs/DEPLOY.md) — on-device bundle, ingest, Android app, parity.
- [MoE](docs/MOE.md) — tiny gates over frozen V2-Distill specialists.
- [Int8 PTQ bake-off](docs/research/ptq_int8.md) — keep int8 for E2/E2cap/E3/E4; everyone else float32 (D39).
- [Contributing](CONTRIBUTING.md) — development, issue reports, and dataset adapters.
- [Results JSON](results/) — published aggregate metrics. Generated tables and plots live under [docs](docs/).
- [Configurations](configs/) — datasets, channels, tasks, and evaluation settings. Implementation: [src/mtmk](src/mtmk/).
- [Dataset audit](datasets/AUDIT.md) — acquired files, verification, labels, and restrictions. [Dataset cards](docs/datasets/README.md) cover the added cohorts.
- [Study protocols](docs/PREREGISTRATION_CCD2.md), the [graded-fault protocol](docs/PREREGISTRATION_CCD2_REAL.md), and the [decision log](docs/DECISIONS.md) record the study design and its changes.

## Licence and citation

The code is [MIT-licensed](LICENSE). Datasets retain their own terms, including non-commercial research restrictions for WESAD and PPG-DaLiA and credentialed access for DREAMT. Raw data, row-level outputs, checkpoints, and exported models are generated or stored locally. See the [dataset audit](datasets/AUDIT.md).

Cite the software using [CITATION.cff](CITATION.cff) and cite each data source you use.
