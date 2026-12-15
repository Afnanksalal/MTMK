# MTMK design

MTMK (Minimal Temporal Metabolic Knowledge) studies selective prediction on existing wearable and ECG datasets. Most sources are openly accessible. DREAMT requires credentialed access.

Question: how should lightweight temporal models behave when wearable channels are missing, and does coverage-conditioned deferral beat imputation, mask-aware training, post-hoc calibration and ensembling at deciding which predictions to keep?

The machine-readable source of truth is `configs/schema.json` (channels, units, ranges, tensor contracts) and `configs/tasks.json` (tasks, datasets, windows, protocol, scenarios, models). See [methods](METHODS.md) and the [decision log](DECISIONS.md).

## 1. Canonical schema

Every model consumes a tensor `X` and a boolean mask `M` of the same shape. A value is either present (mask 1) or missing (NaN, mask 0). The data pipeline never imputes; imputation exists only as baselines A and B.

Registered channels (excerpt; all in `configs/schema.json`):

| Channel | Unit | Valid range | Quantisation step (scenario `quant`) |
|---|---|---|---|
| rmssd | ms | 5 to 250 | 5 |
| sdnn | ms | 5 to 300 | 5 |
| rhr | bpm | 30 to 200 | 5 |
| skin_temp | degC | 28 to 40 | 0.5 |
| spo2 | percent | 70 to 100 | 1 |
| activity | g (mean ENMO) | 0 to 8 | 0.01 |
| activity, NHANES | MIMS per valid minute | 0 to 200 | 1 |
| activity, LifeSnaps | steps per minute (`steps_per_min`) | 0 to 250 | 1 |
| skin_temp, LifeSnaps | degC relative to the wearer's baseline (`degC_rel`) | -12 to 8 | 0.1 |
| sleep_duration, LifeSnaps | hours asleep in the clock hour (`fitbit_hours`) | 0 to 1 | none |
| circadian | (1 + sin(2 pi h / 24)) / 2 | 0 to 1 | none |
| sleep_duration | hours (NHANES: algorithm hours within the hour) | 0 to 16 (0 to 1) | none |
| movement_var | g^2 | 0 to 64 | none |
| resp_proxy | breaths/min | 4 to 40 | 1 |
| tod_sin | sin(2 pi h / 24) | -1 to 1 | none |
| eeg_delta .. eeg_beta | relative power | 0 to 1 | none |
| emg_log | log10 uV | -3 to 4 | none |
| ecg | mV | -10 to 10 | 0.05 |

A task names the unit of a channel when it differs from the registry unit (`units` in `configs/tasks.json`; alt units in `configs/schema.json`). Standardisation is fitted per unit group, so NHANES MIMS, Fitbit steps and accelerometer g never share a scale (D12).

Values outside the valid range become NaN (cleaning, not imputation). Clock-derived channels are NaN when a dataset has no absolute clock. Rectal temperature is never used as skin temperature. Algorithmic sleep is never a PSG label.

## 2. Heads and auxiliary inputs

| Input | Shape | Step | Slots |
|---|---|---|---|
| E1 sleep | `[120, 8]` | 5 min | rhr, rmssd, sdnn, activity, movement_var, skin_temp, resp_proxy, tod_sin |
| E1eeg (variant of E1) | `[120, 8]` | 5 min | eeg_delta, eeg_theta, eeg_alpha, eeg_sigma, eeg_beta, emg_log, resp_proxy, tod_sin |
| E2 state | `[24, 7]` | 5 min | rmssd, rhr, skin_temp, spo2, activity, circadian, sleep_duration |
| E3 drift | `[30, 1]` | 1 day | daily_trend_score |
| E4 personal trend | `[168, 6]` | 1 h | rmssd, rhr, sleep_duration, skin_temp, circadian, activity |
| ECG12 (auxiliary) | `[1000, 12]` | 100 Hz | 12 standard leads |
| ECG1 (auxiliary) | `[900, 1]` | 100 Hz | one lead |

The thyroid head is removed and is rejected by the schema (`forbidden_heads`). Four heads only; E1eeg is a second input variant of the sleep head, and ECG12/ECG1 are auxiliary lead-dropout experiments, not heads.

## 3. Tasks

| Task | Head | Label | Datasets | Protocol |
|---|---|---|---|---|
| E1 | E1 | 4 stages (wake, light, deep, REM), PSG | SleepAccel (31), HMC (151) | 5-fold subject CV |
| E1eeg | E1eeg | 4 stages, PSG | Sleep-EDF cassette (78); telemetry (22) external | 5-fold CV + external |
| E2 | E2 | stress vs non-stress, lab protocol | WESAD (15), PhysioNet wearable-device stress (35) | 5-fold CV x 3 seeds |
| E2act | E2 | dynamic vs static activity | PPG-DaLiA (15) | 5-fold CV x 3 seeds |
| E2cap | E2 | sleep, sedentary, light, MVPA (diary) | CAPTURE-24 (151) | 5-fold CV |
| E3 | E3 | HbA1c >= 5.7 percent, adults | NHANES 2011-2014 (9,593) | 5-fold CV, label-stratified |
| E4 | E4 | next-day channel means (regression) | NHANES 2011-2014 (9,304) | 5-fold CV |
| ECG12 | ECG12 | normal vs abnormal (PTB-XL superclasses) | PTB-XL (18,617 patients) | official folds 1-8 / 9 / 10 x 3 seeds |
| ECG1 | ECG1 | normal, AF, other, noisy (record level) | CinC 2017 (8,528) | 5-fold CV, label-stratified |

Subject counts are subjects with at least one window after cleaning.

Tasks added on 2026-12-12 (D25, D26). They are new tasks, not changes to the nine above, and `primary_family_tasks` in `configs/tasks.json` keeps the CCD v1 Holm family at the original nine.

| Task | Head | Label | Datasets | Protocol |
|---|---|---|---|---|
| E1multi | E1 | 4 stages (wake, light, deep, REM), PSG | SleepAccel (31), HMC (151), Wearanize+ (92), DREAMT (100); external: PSGWatch (33, accelerometer only), BIDSleep (47 people, 253 nights, expert-corrected Dreem labels) | 5-fold CV x 3 seeds, external shift tests |
| E2multi | E2 | stress vs non-stress, lab protocol | WESAD (15), wearable-device stress (35), Stress-Predict (35) | 5-fold CV x 3 seeds |
| E4fit | E4 | next-day channel means (regression), Fitbit units | LifeSnaps (67 of 71 participants) | 5-fold CV x 3 seeds, own units (`steps_per_min`, `fitbit_hours`, `degC_rel`) |

Pooled tasks are compared with their base tasks on identical windows by `mtmk pooling` (pairs E2 with E2multi and E1 with E1multi; `results/pooling.json`, `docs/METHODS.md` section 11). See the [added-task results](RESULTS.md#8-added-datasets-2026-12-12) for the completed comparisons.

## 4. Signal processing and cleaning

Detailed in `docs/METHODS.md`, validated in `results/reliability.json`:

- R-peaks: Pan-Tompkins with adaptive signal/noise levels, T-wave rejection and search-back (MIT-BIH Se 99.47%, PPV 99.53%).
- IBIs: 300-2000 ms, ectopic filter (20 percent from the 11-beat median), successive differences only between adjacent valid beats, at least 10 valid beats per bin, at least 80 percent of in-range IBIs valid for RMSSD/SDNN, HR = 60 / median in-range IBI.
- Respiration: Welch peak in 0.1-0.6 Hz of ECG-derived respiration or a respiration channel; NaN without a clear peak.
- EEG: relative band power per 30 s epoch; artefact (> 500 uV) and flat epochs dropped.
- Accelerometry: ENMO in g; every wrist device's unit is asserted (median magnitude 0.9 to 1.1 g after conversion).
- Temperature: valid range and a 0.5 C per minute jump rule.
- Sleep: 30 s epochs to 5-min bins (>= 6 of 10 agreeing epochs); nights under 4 h dropped; unscored epochs never labelled.

## 5. Windows (decision D14)

Every window carries the same number of observed bins at its right end and NaN before them (E1 and E1eeg: 24 bins = 2 h; E2 and E2act: 3 bins = 15 min; E2cap: 24 bins). Variable left padding encoded the position in a recording and leaked labels (WESAD protocol order). Networks read only the context bins; the input contract keeps its full length.

## 6. Splits and scaling

Subject-grouped folds, seed 1337, dealt stratum by stratum (dataset, plus the label where each subject has one), so every fold holds every dataset. Inside each training fold, 15 percent of subjects (per dataset) are held out for early stopping, temperature scaling and the deferral model. Robust z-score `(x - median) / IQR` per channel, fitted on the training subjects of the fold only; NaN stays NaN.

## 7. Missingness scenarios

Named and seeded per (task, fold, set, scenario), so every method and seed sees the same inputs:

1. `chan75`, `chan50`, `chan25`: keep ceil(level x n) of the channels a window has.
2. `block`: one contiguous gap covering 40 percent of each channel's observed extent.
3. `stale`: the same spans filled with the last observed value and marked observed (a device repeating a stale value).
4. `quant`: values rounded to the registry quantisation step.
5. ECG12 only: `limb6` (six limb leads) and `leadI` (lead I, as a watch).

Training augmentation draws from `full`, channel and block scenarios. `stale` and `quant` are test-only, to measure behaviour under failures the models never saw.

## 8. Models and methods

Masked causal TCN (dilated residual blocks, optional strided stem, last step plus mean pooling), under 100k parameters, asserted in code and tests.

| Method | Training | Selection score |
|---|---|---|
| A | zero-fill | own max probability (regression: minus predicted log-std) |
| B | median-fill | own confidence |
| C | values plus mask | own confidence |
| C+TS | C | confidence after temperature scaling |
| C-gate | C | fraction of channels present |
| C-mcd | C | MC dropout, 10 passes |
| C-ens | C, 3 seeds | deep ensemble (tasks with 3 seeds) |
| CCD-SN | C plus a SelectiveNet head conditioned on channel coverage | selection head |
| **CCD** | C | logistic model of P(correct) from C's output and the input's coverage, fitted on validation subjects |

## 9. Evaluation

Pooled out-of-fold predictions. Metrics: accuracy, balanced accuracy, macro-F1, AUROC, ECE, NLL; AURC, E-AURC and risk at 50 and 80 percent coverage (MAE for regression). 95 percent CIs from a subject-level cluster bootstrap (1,000 resamples), paired across methods. Primary hypothesis: CCD lowers AURC against C under missingness, Holm-corrected over the 47 comparisons from the original nine tasks and their specified missingness scenarios.

## 10. Edge constraint

Parameters under 100k; TFLite export of C plus the deferral model with numerical parity against PyTorch; single-thread latency far under 10 ms per window (`results/export.json`).

## 11. CCD v2

A shift-aware deferral score with nothing fitted to error labels: fault-to-mask (exact-repeat runs above a training-derived threshold become missing), layout support (presence patterns seen in training), a test-time masking ensemble, a SIRC score combining confidence with A-versus-C disagreement, and routing of unsupported layouts to the zero-fill model. Specification: `docs/PREREGISTRATION_CCD2.md`; code: `src/mtmk/ccd2.py`.

### Real sensor faults

The same method and models, unchanged, on recordings whose faults people graded: Noise Holter (ECG1; expert grades Clean, N1, N2) and CinC 2011 set A (ECG12; acceptable or unacceptable). The endpoint is the AUROC of the deferral ranking for the faulty grade, CCD v2 against C's max-softmax, with a minimum gain of 0.02 and Holm correction over three tests. Blind order: inputs and grades are built apart, score files are written without grades, their SHA-256 hashes are committed, and the evaluator refuses to run if a score file changed. Pre-registration: `docs/PREREGISTRATION_CCD2_REAL.md` (tag `ccd2-real-prereg`); code: `src/mtmk/ccd2_real.py`; method detail: `docs/METHODS.md` section 12. Result: 1 of 3 tests pass. CCD v2 beats C on CinC 2011 (AUROC 0.72 against 0.49, dead and out-of-range leads) and adds nothing on Noise Holter (additive noise); see `docs/RESULTS_CCD2_REAL.md`.

## 12. MTMK v2 benchmark

The v2 benchmark uses the same task contracts, subject folds, and missingness draws for paired comparisons. Teachers train with the original availability masks. Edge students train with augmented masks and teacher targets. The edge parameter budget applies to students. See [v2 methods](METHODS.md#mtmk-v2-teacher-and-edge-student) and [results](RESULTS_V2.md). The study evaluates performance on proxy labels and forecasting targets.
