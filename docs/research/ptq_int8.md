# Int8 PTQ of V2-Distill

Fold-0 bake-off of calibrated int8 PTQ on all 12 frozen V2-Distill students. **Keep int8 only where quality held (OK) or drifted softly; every other specialist stays float32** (D39).

```bash
.venv/bin/mtmk v2-ptq --fold 0
.venv/bin/mtmk plots v2_int8_comparison
```

| Artifact | Path |
|---|---|
| Full probe JSON | [`results/v2/ptq_int8.json`](../../results/v2/ptq_int8.json) |
| Comparison figure | [`docs/figures/v2_int8_comparison.png`](../figures/v2_int8_comparison.png) |
| Kept int8 TFLite (local) | `artifacts/export_v2/{E2,E2cap,E3,E4}/model_int8_ptq.tflite` |

Machine ids stay as config keys; titles are from `configs/tasks.json`.

## Keep int8 PTQ (ship-eligible)

| Task | Id | Metric | Float32 | Int8 PTQ | Δ | Size |
|---|---|---|---:|---:|---:|---:|
| Lab stress detection | E2 | acc | 0.827 | 0.832 | **+0.5 pp** | 51% |
| Free-living behaviour | E2cap | acc | 0.858 | 0.855 | **−0.3 pp** | 51% |
| HbA1c risk from activity | E3 | acc | 0.644 | 0.644 | **0.0 pp** | 52% |
| Next-day wearable trends | E4 | mae | 0.911 | 0.961 | +0.050 (soft) | 49% |

## Stay float32 (PTQ failed — artifacts removed)

| Task | Id | Δ vs float32 |
|---|---|---:|
| Dynamic vs static activity | E2act | −16.2 pp |
| Multi-cohort stress detection | E2multi | −11.0 pp |
| Wearable sleep staging | E1 | −10.1 pp |
| EEG sleep staging | E1eeg | −20.7 pp |
| Multi-cohort sleep staging | E1multi | −6.8 pp |
| Next-day Fitbit trends | E4fit | MAE +1.160 |
| Single-lead ECG rhythm | ECG1 | −13.0 pp |
| 12-lead ECG abnormal | ECG12 | −28.1 pp |

QAT on wearable sleep / 12-lead ECG did not recover those failures; it is not part of the ship path. Probe numbers remain in [`qat_int8.json`](../../results/v2/qat_int8.json) for the record only.

![Int8 PTQ quality change across all 12 tasks](../figures/v2_int8_comparison.png)

## Decision

- **Int8 PTQ keep set:** E2, E2cap, E3, E4 (`mtmk.quantize_v2.PTQ_KEEP`).
- **Float32 for everyone else**, including the default deploy bundle specialists.
- Re-run a host-specific bake-off before promoting any failed task to int8.
