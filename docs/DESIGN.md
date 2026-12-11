# MTMK design

Project: **MTMK** (Minimal Temporal Metabolic Knowledge). Separate from Nyvra. Public data only, CPU-scale models, no product claims.

Paper question: how should lightweight temporal models behave when wearable channels are missing, and can coverage-conditioned deferral beat imputation and post-hoc calibration?

## 1. Canonical schema

Every expert consumes a tensor `X` plus a boolean mask `M` of the same shape. A channel is either present (value, mask 1) or missing (NaN, mask 0). No imputation inside the data pipeline. Imputation, if used, is an explicit baseline.

Nominal channels, in fixed order, with units:

| Slot | Channel | Unit | Valid range |
|---|---|---|---|
| c0 | rmssd | ms | 5 to 250 |
| c1 | sdnn | ms | 5 to 300 |
| c2 | rhr | bpm | 30 to 200 |
| c3 | skin_temp | Celsius | 28 to 40 |
| c4 | spo2 | percent | 70 to 100 |
| c5 | activity | g | 0 to 8 |
| c6 | circadian | unitless 0 to 1 | 0 to 1 |
| c7 | sleep_duration | hours | 0 to 16 |

Nominal set = this order. Every dataset adapter writes into these slots and leaves the rest NaN. The mask is derived mechanically from NaN.

Derived channels used by E1 only, registered after the nominal eight: c8 movement_var (g^2, from activity), c9 resp_proxy (unitless, from ECG or chest/oro-nasal respiration), c10 tod_sin (unitless -1 to 1).

### Unit and clock rules (decided 2026-12-11, see D11 and D12)

- Every adapter writes the unit it converted to. The manifest CSV carries a `unit_tag` per channel. A channel is never written in a unit other than the registry unit, except as below.
- activity (g): Axivity (CAPTURE-24) and SleepAccel are already in g. Empatica E4 wrist ACC in WESAD is raw counts and is converted with `g = counts / 64`. The PPG-DaLiA `.pkl` wrist ACC is already in g and is not divided. Both rules were checked on the data: the median resting magnitude is about 63 counts for WESAD (so 1 g = 64 counts) and 1.0 for the DaLiA `.pkl`. Adapters assert that the converted median magnitude is within 0.9 to 1.1 g and fail otherwise. RespiBAN chest ACC is already in g and is not used for activity.
- activity from NHANES is the hourly MIMS sum (`PAXMTSH`, confirmed in the CDC codebook). The adapter writes MIMS per valid minute (`PAXMTSH / PAXVMH`) and NaN where `PAXVMH` is 0. MIMS has no valid conversion to g. It is written to c5 with `unit_tag=mims`. Standardisation statistics are fit per `unit_tag` group on the train split, so g and MIMS values are never pooled in one median/IQR. A model trained on both groups sees robust z-scores only.
- tod_sin and circadian are NaN when the source has no absolute clock. SleepAccel timestamps are relative to PSG start, so both stay NaN. They are never rebuilt from recording-relative time.
- Rectal temperature (Sleep-EDF) is not skin_temp. It stays out of c3.
- NHANES sleep-wake minutes are algorithm output. They may fill sleep_duration only with `unit_tag=algo`, and never count as a PSG label.

## 2. Four heads, unchanged shapes

| Head | Input | Output | Label source |
|---|---|---|---|
| E1 sleep | `[N, 120, 8]`, 5-min steps, 10 h | 4-class stage probs | SleepAccel PSG; Sleep-EDF PSG |
| E2 state/trend | `[N, 24, 7]`, 5-min steps, 2 h | 0 to 1 score + 6 components | WESAD/PPG-DaLiA state proxy (stress vs baseline, activity class) |
| E3 drift | `[N, 30, 1]`, daily | z-score, severity, sustained | NHANES HbA1c group (`LBXGH` from `GHB_G/H`): below 5.7 percent vs 5.7 and above, adults only. Population-level label, not a diagnosis. 7 real days padded to 30 with mask |
| E4 personal trend | `[N, 168, 6]`, hourly, 7 days | next-day channel baselines | self-supervised: forecast next-day mean per channel |

The thyroid head is removed. The study is general temporal trend and change modeling, not disease-specific.

Channel subsets per head:

- E1: rhr, rmssd, sdnn, activity, movement_var (derived from activity), skin_temp, resp_proxy (derived from ECG or chest band when present), tod_sin.
- E2: rmssd, rhr, skin_temp, spo2, activity, circadian, sleep_duration.
- E3: daily trend score only, computed as a documented deterministic function of available channels. The mask records which channels fed it.
- E4: rmssd, rhr, sleep_duration, skin_temp, circadian, activity.

Fixed slot order per head (index = last tensor axis):

| Head | Slots, in order |
|---|---|
| E1 `[120,8]` | 0 rhr, 1 rmssd, 2 sdnn, 3 activity, 4 movement_var, 5 skin_temp, 6 resp_proxy, 7 tod_sin |
| E2 `[24,7]` | 0 rmssd, 1 rhr, 2 skin_temp, 3 spo2, 4 activity, 5 circadian, 6 sleep_duration |
| E3 `[30,1]` | 0 daily trend score |
| E4 `[168,6]` | 0 rmssd, 1 rhr, 2 sleep_duration, 3 skin_temp, 4 circadian, 5 activity |

Channel renaming is done in the adapter, never in the model.

## 3. Dataset to head matrix

| Dataset | E1 | E2 | E3 | E4 |
|---|---|---|---|---|
| WESAD | no | yes (stress proxy) | no | no |
| PPG-DaLiA | no | yes (activity proxy) | no | no |
| BIDMC | no | no | no | no |
| SleepAccel | yes | no | no | no |
| Sleep-EDF | yes (EEG-only variant) | no | no | no |
| PTB-XL | no | aux ECG lead-dropout | no | no |
| NHANES | no | no | weak | weak |
| CAPTURE-24 | no | no | no | partial 24 h |

Honest consequence: E1 has 1 to 2 usable datasets, E2 has 2, E3 and E4 are weak. The paper's empirical core is E1 + E2 + an ECG lead-dropout auxiliary experiment. E3/E4 are secondary trend studies.

### Label mappings (fixed here, applied in adapters)

- E1 4-class: wake (SleepAccel 0, Sleep-EDF W), light (N1, N2: codes 1, 2), deep (N3, N4: codes 3, 4), REM (SleepAccel 5, Sleep-EDF R). SleepAccel -1 and Sleep-EDF "?" are unscored: the epoch is dropped from labels, never mapped to a class.
- E2: WESAD baseline (1) vs stress (2), with amusement (3) and meditation (4) as separate classes or excluded, decided in the E2 config. Transient (0) and 5 to 7 are ignored. PPG-DaLiA uses activity ids 1 to 8; 0 (no activity) is ignored.
- E3: HbA1c below 5.7 vs 5.7 and above, adults only.

## 4. Cleaning

- RR intervals: keep 300 to 2000 ms, drop beats adjacent to a gap > 2 s, require at least 10 valid beats per window for RMSSD/SDNN.
- HR: 30 to 220 bpm, drop samples flagged by the device or outside physiologic range.
- ACC: resample to the head's step size, compute vector magnitude and movement variance.
- Temperature: 28 to 40 Celsius, reject warm-up spikes above 0.5 C per minute.
- SpO2: 70 to 100 percent, reject warm-up and motion-flagged samples.
- Sleep: 30 s epochs aggregated to 5-min majority stage; nights under 4 h dropped.
- Duplicate or overlapping windows: removed, with a one-window guard band.
- No cross-subject mixing inside a window.

## 5. Standardisation

- Fit only on the training split.
- Per channel: median and IQR, robust z-score `(x - median) / IQR`. Chosen because wearable channels have heavy tails and artifact outliers.
- Missing values stay NaN after scaling. Mask separate.
- Val and test use train statistics, never their own.
- Export min-max parameters for the TFLite edge build, documented separately.

## 6. Splits

- Subject-grouped, 70/15/15, fixed seed 1337.
- Stratify by label where a subject has a single dominant label; otherwise round-robin by subject.
- Dataset-stratified: every split contains every dataset, so no split is single-dataset.
- External validation: one dataset fully held out per task (BIDMC for HRV reliability; Sleep-EDF as the EEG-only contrast).
- Guard band: no window from the same subject or adjacent time block appears in two splits.
- Manifest CSV with subject id, dataset, head, window start, label, split, and a content hash. Frozen once generated.

## 7. Missingness protocol

Simulate realistic loss, not random dropout:

1. Whole-channel loss: one or more sensors absent for the entire window.
2. Block loss: contiguous missing spans (motion, charging, watch off), 5 min to 8 h.
3. Stale values: last observation carried forward with a staleness mask.
4. Quantisation and noise: coarse HR bins, SpO2 1 percent steps.
5. Coverage levels: 25, 50, 75, 100 percent of channels present, evaluated as a curve.

Each condition is a named scenario with a seed, so results are reproducible.

## 8. Experiments

- Baseline A: zero-fill plus standard model.
- Baseline B: mean or median imputation.
- Baseline C: mask-aware training, no abstention.
- Ours: mask-aware training plus coverage-conditioned deferral.
- Metrics: accuracy and AUROC at full coverage; risk-coverage curve, selective accuracy, ECE, and AURC under missingness.
- Edge constraint: parameters under 100k, CPU inference under 10 ms per window, TFLite export checked.

## 9. Open decisions

1. E2 label is a proxy. Stress state is not a metabolic score. The paper must say so.
2. E3 padding 7 real days to 30 is weak. Label is now HbA1c group (D11). Accept as secondary or drop E3 from the main results; do not replace the label with synthetic data.
3. E4 forecast horizon and target definition need a fixed choice before training.

## 10. What this is not

Not a clinical validation. Not the Nyvra metabolic score. Not a diagnostic claim. The synthetic Nyvra models are used only as an architecture reference and as a negative baseline in the separate synthetic-to-real audit.
