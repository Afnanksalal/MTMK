# MTMK On-Device Android Reference App

Production-structured Kotlin + Jetpack Compose + LiteRT reference application for the MTMK on-device Mixture-of-Experts (MoE) package (`com.mtmk.deploy`).

## Highlights

- **Hard-routed MoE on LiteRT (`com.google.ai.edge.litert:litert:1.4.2`)**: runs tiny observation-mask gates (`gates/group.tflite`, `gates/expert_<group>.tflite`) and invokes **at most one** frozen V2-Distill specialist per routed window (`experts/<task>/model.tflite`, single-threaded CPU execution).
- **Ship set only (D37)**: `E1`, `E1eeg`, `E2`, `E2act`, `E2cap`, `E4`, `E4fit`, `ECG12`. Local research heads (`E1multi`, `E2multi`, `E3`, `ECG1`) are rejected at load time by `ManifestLoader`.
- **State group pinned UX**: because `E2` (stress), `E2act` (static vs dynamic), and `E2cap` (free-living behavior) share one identical `[24, 7]` input contract, the dashboard always lets the user explicitly pin `E2 | E2act | E2cap`. `sleep` free-routes `E1` vs `E1eeg`, and `trends` resolves `E4` vs `E4fit` by physical-unit buffer key.
- **Golden-vector mask features**: `MaskFeatureExtractor` is a float32 Kotlin twin of `src/mtmk/deploy/features.py` & `src/mtmk/moe/features.py` (including nullable `input_order` placeholders and manifest gate width assertions).
- **Android Health Connect integration**: reads HR, HRV (RMSSD), steps, SpO₂, skin temperature, sleep sessions, and respiratory rate via `androidx.health.connect:connect-client:1.1.0` using a slot map synced with `src/mtmk/deploy/ingest/health_connect_map.py`.
- **Replay Mode**: bundled multi-modality sample scenarios (`assets/replay/scenarios.json`) let you inspect full sleep staging, stress/activity, 7-day trend forecasting, 12-lead ECG screening, and coverage-conditioned deferral without a wearable.

---

## Plugging In the Python Deploy Bundle

### 1. Export the bundle from Python (repo root)

```bash
.venv/bin/mtmk moe-train --fold 0 --seed 0
.venv/bin/mtmk deploy-export --fold 0 --seed 0
```

This creates `artifacts/deploy/f0_s0/` containing `manifest.json` (with 35 SHA-256 digests), `labels.json`, `gates/*.tflite` (+ desktop `.onnx`), and `experts/<task>/{model.tflite,contract.json}`.

### 2. Copy the bundle into Android assets

Use the bundled shell script (recommended, includes SHA-256 verification and strips optional `.onnx` desktop twins to keep the APK ~2.4 MB):

```bash
./mobile/android/scripts/copy_assets.sh
# Optional flags:
# ./mobile/android/scripts/copy_assets.sh --fold 0 --seed 0
# ./mobile/android/scripts/copy_assets.sh --bundle /abs/path/to/f0_s0 --include-onnx
```

Or run the Gradle sync task from `mobile/android/`:

```bash
./gradlew syncDeployBundle
# Override fold/seed or path:
# ./gradlew syncDeployBundle -PmtmkFold=0 -PmtmkSeed=0
# ./gradlew syncDeployBundle -PmtmkBundleDir=/abs/path/to/bundle
```

Expected asset tree under `mobile/android/app/src/main/assets/deploy/`:

```text
assets/deploy/
├── manifest.json
├── labels.json
├── gates/
│   ├── group.tflite          (width 35)
│   ├── expert_sleep.tflite   (width 28)
│   ├── expert_state.tflite   (width 15)
│   ├── expert_trends.tflite  (width 13)
│   └── expert_ecg.tflite     (width 18)
└── experts/
    ├── E1/{model.tflite,contract.json}
    ├── E1eeg/{model.tflite,contract.json}
    ├── E2/{model.tflite,contract.json}
    ├── E2act/{model.tflite,contract.json}
    ├── E2cap/{model.tflite,contract.json}
    ├── E4/{model.tflite,contract.json}
    ├── E4fit/{model.tflite,contract.json}
    └── ECG12/{model.tflite,contract.json}
```

> **Note:** `app/build.gradle.kts` sets `androidResources { noCompress += listOf("tflite") }` so LiteRT can memory-map `.tflite` files directly from APK assets. Model binaries stay git-ignored under `mobile/android/.gitignore` per D34/D37.

---

## Requirements & Building

### Prerequisites

- **JDK 17**
- **Android SDK** (`compileSdk = 35`, `minSdk = 26`, Build-Tools 35) — set `ANDROID_HOME` or open `mobile/android/` in **Android Studio Ladybug / Meerkat+**.
- **Gradle 8.10.2** (Android Studio will bootstrap the wrapper automatically, or install `gradle` locally and run `gradle wrapper` once to generate `gradlew`).

> **Headless host note:** If building on a Linux server without JDK 17 / Android SDK installed, install Temurin JDK 17 + Android Command-Line Tools (`sdkmanager "platforms;android-35" "build-tools;35.0.0"`), set `ANDROID_HOME`, and run Gradle below.

### Build & Unit Test Commands

From `mobile/android/`:

```bash
# Sync exported bundle into app/src/main/assets/deploy/
gradle syncDeployBundle

# Run JVM unit tests (MaskFeatureExtractor parity, ManifestLoader, Orchestrator, HealthConnectSlotMap)
gradle testDebugUnitTest

# Assemble debug APK
gradle assembleDebug

# Install on a connected device or emulator
gradle installDebug
```

---

## Module Architecture (`com.mtmk.deploy`)

| Package / File | Responsibility |
|---|---|
| `core/Models.kt` | `@Serializable` manifest/contract schemas, `WindowTensor`, `WindowBuffer`, `GateDecision`, `DeferralPolicy`, `PredictionResult` |
| `core/BundleAssetSource.kt` | `BundleSource` abstraction (`AssetManagerBundleSource` for APK assets + mmap, `DirectoryBundleSource` for JVM tests) |
| `core/ManifestLoader.kt` | Loads & validates `manifest.json`, `labels.json`, specialist contracts, SHA-256 hashes, gate feature widths (`manifest.parity.gates.*.width`), `local_only`/`E1multi` guard, and `E4`/`E4fit` unit buffer keys |
| `core/LabelCatalog.kt` | Loads `labels.json`, verifies contract parity, provides UI display names & physical units |
| `core/MaskFeatureExtractor.kt` | Float32 Kotlin twin of `src/mtmk/deploy/features.py` (`coverageSummary`, `channelCoverage`, `groupFeatures`, `expertFeatures`) |
| `core/LiteRtEngine.kt` | `InterpreterBackend` interface + `AndroidLiteRtBackend` (`org.tensorflow.lite.Interpreter`, `runSignature`, `numThreads = 1`) |
| `core/GateRunner.kt` | Runs tiny gate `.tflite` models with `-Infinity` masking over unavailable candidates and hard `argmax` |
| `core/SpecialistRunner.kt` | Runs frozen specialist `.tflite` models (`values`, `mask` -> `probabilities`/`mean`/`std` + `defer_score`) |
| `core/Orchestrator.kt` | Hard-routed MoE orchestrator (`predictWindow`, `predictDashboardSuite` with pinned `state` task) |
| `health/HealthConnectSlotMap.kt` | Health Connect record -> MTMK slot mapping & valid ranges (**SYNC WITH** `src/mtmk/deploy/ingest/health_connect_map.py` and `slots.py`) |
| `health/HealthConnectWindowBuilder.kt` | Time-binned window builder (pro-rata steps/min, pro-rata sleep hours, baseline-aware skin temp, local clock `tod_sin`/`circadian`, range clipping without imputation) |
| `health/HealthConnectRepository.kt` | Android `HealthConnectClient` reader for HR, HRV RMSSD, steps, SpO₂, skin temperature, sleep sessions, and respiratory rate |
| `replay/ReplayRepository.kt` | Loads bundled demo scenarios from `assets/replay/scenarios.json` (supports both compact parametric and raw dense `[T][C]` JSON windows) |
| `replay/EcgCsvParser.kt` | 100 Hz 10 s ECG CSV parser with schema lead order `I..V6` and Einthoven/Goldberg limb derivation (**SYNC WITH** `ecg_file.py`) |
| `replay/FallbackDemoPredictor.kt` | Clearly badged preview predictor used only if `assets/deploy/` has not been synced yet |
| `ui/*` | Jetpack Compose Material 3 app: `OverviewScreen` (Sleep, pinned Stress/Activity, 7-day Trends, 12-lead ECG, Deferral alert), `SignalsScreen` (mask coverage & waveform plots), `RoutingScreen` (gate logits, threshold sliders, pinned specialist probe), `SourcesScreen` (Replay & Health Connect) |

---

## Health Connect Sync Notes

Keep `HealthConnectSlotMap.kt` synchronized with `src/mtmk/deploy/ingest/health_connect_map.py` and `src/mtmk/deploy/ingest/slots.py`:

- **Consumer trends -> `E4fit`**: `StepsRecord` (`steps_per_min`), `SleepSessionRecord` (`fitbit_hours`, 0..1 h/h), `SkinTemperatureRecord` (`degC_rel`), `HeartRateVariabilityRmssdRecord` (`rmssd`), local clock `circadian`.
- **E1 / E2 activity**: requires wrist acceleration in `g`, **not** Health Connect step counts (steps are never cross-fed into `E1`/`E2`).
- **Unobserved training slots stay masked**: slots absent from `contract.scaler.observed` (e.g., `spo2` in `E2`, `rhr` in `E4fit`, `skin_temp` in `E1`) remain `mask = 0` — never imputed.
- **Skin temperature conversion**: `SkinTemperatureRecord` deltas feed `E4fit` directly (`degC_rel`); absolute `degC` for `E2` requires `record.baseline` (or a wearer baseline).
