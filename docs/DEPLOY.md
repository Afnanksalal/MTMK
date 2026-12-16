# Deploy: the on-device package

MTMK reaches a phone as a deploy bundle: tiny MoE gates plus frozen V2-Distill TFLite specialists. An Android app feeds Health Connect (and optional ECG files) and returns labels on device. See [D37](DECISIONS.md#d37-product-is-the-on-device-package-not-a-benchmark), [D38](DECISIONS.md#d38-deploy-bundle-format-android-first-host-health-connect-ingest), and [MOE.md](MOE.md).

## Status

| Piece | Where | Status |
|---|---|---|
| Specialists (V2-Distill TFLite) | `artifacts/export_v2/<task>/` (ship links under `deploy_v2/`) | Landed |
| MoE gates, ship set by default | `mtmk moe-train`, `mtmk moe-eval` | Landed (`--research` for research experts) |
| Bundle export | `mtmk deploy-export` | Landed |
| Python reference prediction | `mtmk deploy-predict` | Landed |
| Wearable + ECG ingest | `src/mtmk/deploy/ingest/` | Landed |
| Android app | `mobile/android/` (`com.mtmk.deploy`, LiteRT + Health Connect) | Landed (build needs JDK 17 + Android SDK 35) |

## Architecture

```mermaid
flowchart LR
    HC[Health Connect records] --> IN[Ingest: slots, units, windows, masks]
    ECG[ECG file: 12 leads, 100 Hz] --> IN
    IN --> GR[Group gate]
    GR --> EG[Expert gate per group]
    EG --> EX[Frozen V2-Distill TFLite specialist]
    EX --> OUT[Probabilities or forecast, plus defer_score]
    subgraph Bundle[artifacts/deploy/fF_sS/]
        GR
        EG
        EX
    end
```

Each window is a values tensor and a mask of the same shape. Missing entries use mask 0. Gates read mask-derived features only. Ship groups are hard-routed: one specialist per group. Soft blending is research-only (E1+E1multi).

## Ship set

| Group | Specialists | Input window | Output |
|---|---|---|---|
| sleep | E1, E1eeg | `[120, 8]`, 5 min steps | wake, light, deep, rem |
| state | E2, E2act, E2cap | `[24, 7]`, 5 min steps | stress, dynamic activity, or four activity classes |
| trends | E4, E4fit | `[168, 6]`, 1 h steps | next-day mean and std per target slot |
| ecg | ECG12 | `[1000, 12]`, 100 Hz | normal or abnormal |

Canonical list: `SHIP_TASKS` in `src/mtmk/moe/groups.py`. E1eeg needs PSG band powers; a phone with only wearable data leaves it unavailable.

**Always pin the specialist for the state group.** E2, E2act, and E2cap share one E2 tensor; mask features cannot tell them apart. Pass `task=` (`E2` / `E2act` / `E2cap`). Sleep can free-route E1 vs E1eeg. Trends pick E4 vs E4fit by unit buffer key.

## Bundle layout

Git-ignored binaries under D34. Export writes:

```
artifacts/deploy/f0_s0/
├── manifest.json        # version, tasks, groups, sha256, parity
├── labels.json
├── gates/
│   ├── group.tflite / group.onnx
│   └── expert_<group>.tflite / .onnx
└── experts/
    └── <task>/{model.tflite, model.onnx, contract.json}
```

`DeployRuntime` loads TFLite gates and one specialist per window. It refuses wrong versions, bad SHA-256, `local_only` contracts, and E1multi. ONNX twins are for parity and non-LiteRT hosts.

## Commands

Specialists must already exist under `artifacts/export_v2/` (or `deploy_v2/` links). Gates under `artifacts/moe/`.

```bash
.venv/bin/mtmk moe-train --fold 0 --seed 0
.venv/bin/mtmk moe-eval --fold 0 --seed 0
.venv/bin/mtmk deploy-export --fold 0 --seed 0
.venv/bin/mtmk deploy-predict --synthetic
.venv/bin/mtmk deploy-predict --processed E1 --index 0
.venv/bin/mtmk deploy-predict --ecg path/to/ecg.npy
./mobile/android/scripts/copy_assets.sh
cd mobile/android && ./gradlew installDebug   # JDK 17 + SDK 35
```

Ship catalog is the default. There is no `moe-train ship` alias. Use `--research` only for the full research package (never written by `deploy-export`).

## Slot and unit policy

Canonical maps: `mtmk.deploy.ingest` (`resolve`, `support_matrix`, `profile`).

1. Unit mismatch → mask 0 (no silent rescale).
2. Missing step → mask 0; NaN never reaches a model.
3. Consumer phones use **E4fit** for trends (`steps_per_min`, `fitbit_hours`, `degC_rel`). E1/E2 `activity` in g needs accelerometer (`push_accel`), not steps.
4. Never-observed training slots (`scaler.observed`) stay masked.
5. Absolute↔relative skin temperature needs `skin_temp_baseline_c`.
6. Android keeps a `SYNC WITH` copy of `health_connect_map.py`.

| Slot | E4 (NHANES) | E4fit (Fitbit / phone) |
|---|---|---|
| `sleep_duration` | `algo_hours` | `fitbit_hours` |
| `skin_temp` | `registry` | `degC_rel` |
| `activity` | `mims_per_min` | `steps_per_min` |

## ECG file path

File-based, not live BLE. Specialist ECG12: leads I, II, III, aVR, aVL, aVF, V1–V6.

- `EcgFileAdapter`: `.npy` / CSV; 100 Hz; first 10 s; named columns or schema order; 8-col I, II, V1–V6 derives limb leads from I+II.
- Out-of-range mV → masked. Short records raise unless `allow_short`.
- Ship path is ECG12 only. Label is a research screening signal, not a diagnosis.

## Parity requirements

Recorded in `manifest.json` `parity` on `deploy-export`.

| Check | Tolerance |
|---|---|
| TFLite / ONNX expert vs PyTorch (classification) | 2e-6 absolute |
| TFLite / ONNX expert vs PyTorch (regression) | 2e-5 absolute (+ 1e-6 relative for physical units) |
| Gates TFLite / ONNX vs PyTorch logits (`f0_s0`) | ≤ 9.54e-7 absolute (atol 2e-6); chosen expert identical |
| Android LiteRT vs `deploy-predict` | Same tolerances; group / specialist / class match (device run) |
| Edge budget (D2) | &lt;100k params and &lt;10 ms / window / specialist on one CPU thread |

Default specialists are **float32 TFLite**. Fold-0 PTQ bake-off: keep int8 only for E2 / E2cap / E3 / E4; sleep, ECG, E2act/E2multi, and E4fit stay float32 ([ptq_int8.md](research/ptq_int8.md), D39). Failed-task int8 exports are not kept.

## What is not shipped

- Research heads E1multi, E2multi, E3, ECG1
- Soft blending on the ship path
- Training code, raw datasets, checkpoints in the APK
- Cloud inference
- iOS app shell (ONNX artifacts prepared; app is follow-up)
- Clinical claims; live 12-lead BLE streaming

## Licence note

Bundles include models trained under dataset-specific terms (e.g. non-commercial research for WESAD and PPG-DaLiA). See [the dataset audit](../datasets/AUDIT.md) before redistributing a bundle.
