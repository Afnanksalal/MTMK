# Methods

The [package](../src/mtmk/) implements the methods using [repository configurations](../configs/). Source filenames in section headings refer to paths under `src/mtmk/`.

## 1. Data

Twelve core public datasets (thirteen downloads: NHANES accelerometry and NHANES labs are separate), downloaded by `datasets/download_core.sh` with checksum verification where the publisher provides it (`data/STATUS.txt`, `datasets/AUDIT.md`). Eight datasets were added on 2026-12-12 (second table); they enter as new tasks, so the results of the core tasks stay reproducible (D25). The CCD v2 confirmation sets (Georgia, Chapman-Shaoxing and Ningbo, UCDDB) are described in `docs/PREREGISTRATION_CCD2.md`. Raw data are never committed. DREAMT requires PhysioNet credentials and a data-use agreement. Access and usage terms for each source are in the [dataset audit](../datasets/AUDIT.md).

| Dataset | Used for | Subjects used | Licence |
|---|---|---|---|
| SleepAccel (Walch et al. 2019) | E1 | 31 | ODC-By 1.0 |
| HMC sleep staging 1.1 (Alvarez-Estevez and Rijsman 2021) | E1 | 151 | CC BY 4.0 |
| Sleep-EDF Expanded (Kemp et al. 2000) | E1eeg, cassette CV and telemetry external | 78 + 22 | ODC-By 1.0 |
| WESAD (Schmidt et al. 2018) | E2 | 15 | non-commercial research |
| Wearable-device stress dataset (PhysioNet, Hongn et al. 2025) | E2 | 35 | ODC-By 1.0 |
| PPG-DaLiA (Reiss et al. 2019) | E2act | 15 | non-commercial research |
| CAPTURE-24 (Chan et al. 2024) | E2cap | 151 | CC BY 4.0 |
| NHANES 2011-12 and 2013-14 PAM, DEMO, GHB | E3, E4 | 9,593 / 9,304 adults | public domain |
| PTB-XL 1.0.3 (Wagner et al. 2020) | ECG12 | 18,617 patients | CC BY 4.0 |
| PhysioNet/CinC Challenge 2017 (Clifford et al. 2017) | ECG1 | 8,528 recordings | ODC-By 1.0 |
| MIT-BIH Arrhythmia (Moody and Mark 2001) | R-peak detector validation | 48 records | ODC-By 1.0 |
| BIDMC PPG and respiration (Pimentel et al. 2017) | HRV and respiration validation | 53 records | ODC-By 1.0 |

Added datasets (data cards in `docs/datasets/`):

| Dataset | Used for | Subjects used | Licence |
|---|---|---|---|
| Wearanize+ OA PlugNPlay v1.1 (Sikder et al. 2025) | E1multi train | 92 nights | CC BY 4.0 |
| Stress-Predict (Iqbal et al. 2022) | E2multi train | 35 | MIT |
| LifeSnaps (Yfantidou et al. 2022) | E4fit | 67 of 71 | CC BY 4.0 |
| PSGWatch (Biegański et al.) | E1multi external | 33 nights | CC BY 4.0 |
| Noise Holter Database 1.0.0 | CCD v2 real faults, ECG1 | 197 patients | ODC-By 1.0 |
| CinC Challenge 2011, set A (Silva et al. 2011) | CCD v2 real faults, ECG12 | 998 recordings | ODC-By 1.0 |
| DREAMT 2.2.0 (Wang et al.) | E1multi train | 100 participants, one night each, 7,562 windows | PhysioNet Restricted Health Data 1.5.0 |
| BIDSleep 1.0.1 (Song et al. 2026) | E1multi external | 47 people, 253 nights, 15,095 windows | ODC-By 1.0 |

## 2. Signal processing [`signal/`]

**R-peaks** (`signal/ecg.py`). 5-15 Hz Butterworth band-pass (zero phase), derivative, squaring, 150 ms moving-window integration. Pan-Tompkins decisions: signal and noise peak levels updated with weight 0.125, threshold = noise + 0.15 (signal - noise), 200 ms refractory period, T-wave rejection inside 360 ms (slope below half of the previous beat's), and one search-back per beat at half threshold over gaps longer than 1.66 times the mean of the last 8 RR intervals. Each detection is refined to the band-passed extremum within 100 ms, with polarity taken from the median beat. The threshold fraction was chosen on MIT-BIH, so the MIT-BIH figures are in-sample; BIDMC (ECG against PPG) is the held-out check.

**Inter-beat intervals and HRV** (`signal/hrv.py`). IBIs outside 300-2000 ms are invalid. An IBI more than 20 percent away from the median of its 11-beat neighbourhood is ectopic or an artefact. Two beats are adjacent when the gap between them is at most their IBI plus 0.1 s, so successive differences never span a missing beat. Per bin: HR = 60 / median in-range IBI (at least 10); RMSSD and SDNN need at least 10 valid IBIs and at least 80 percent of the in-range IBIs to be valid, otherwise the rhythm is too irregular for HRV and both are NaN.

**Respiratory rate** (`signal/resp.py`). ECG-derived respiration uses the R-peak amplitude series resampled to 4 Hz. Respiration channels are used directly. Rate = Welch spectral peak in 0.1-0.6 Hz; NaN when the peak (5 frequency bins) holds less than 15 percent of the in-band power.

**EEG** (`signal/eeg.py`). Relative power in delta 0.5-4, theta 4-8, alpha 8-12, sigma 12-15 and beta 15-30 Hz over 0.5-30 Hz, Welch with 4 s segments, per 30 s epoch. Epochs with |x| > 500 uV or SD < 1 uV are NaN. EMG level = log10 of the mean of an envelope channel (Sleep-EDF cassette, 1 Hz) or of the RMS of a raw channel (telemetry, 100 Hz).

**PPG** (`signal/ppg.py`). 0.5-8 Hz band-pass, peaks at least 0.33 s apart with prominence above 30 percent of the median 1.5 s peak-to-peak span. Used only for the BIDMC validation.

**Accelerometry.** ENMO = max(||a|| - 1, 0) in g (van Hees et al. 2013). Every adapter asserts that the median acceleration magnitude after its unit conversion lies in 0.9-1.1 g: WESAD and the PhysioNet stress dataset store E4 counts (1/64 g), the PPG-DaLiA pickle stores g, CAPTURE-24 and SleepAccel store g.

**Skin temperature.** 28-40 C; a minute is invalid when its mean jumps more than 0.5 C from the previous minute.

## 3. Adapters [`adapters/`]

Each adapter turns one subject into samples in the task's tensor contract. Dataset-specific facts handled there:

- **WESAD and PPG-DaLiA**: the pickles hold a crop of the E4 session, but the E4 inter-beat intervals are timed from the session start. The crop offset is found by locating the pickle's BVP inside `BVP.csv` (exact match) and the IBI times are shifted onto the crop. Without this the HRV channels are 82 s to 26 min out of step with the labels.
- **WESAD labels**: baseline and amusement are non-stress, TSST is stress (the WESAD paper's binary task).
- **Wearable-device stress dataset**: segments from `tags.csv` with the session start prepended, following the dataset notebook; baseline and rests are non-stress, Stroop, TMCT, opinion and subtraction tasks are stress. S02 is truncated where its duplicated export starts, f07's PPG and temperature are NaN (protective dock left on), f14 is excluded (split recording without usable tags). These are the defects listed in the dataset's `data_constraints.txt`.
- **PPG-DaLiA activity**: sitting, driving, lunch and working are static; stairs, cycling and walking are dynamic; table soccer and transients are ignored.
- **HMC**: ECG at 256 Hz; clock times are recorded (dates are anonymised), so `tod_sin` is available.
- **Sleep-EDF**: cassette nights are trimmed to 30 minutes before sleep onset and after the last sleep epoch; a non-compliant telemetry hypnogram is read with a direct EDF+ annotation parser.
- **CAPTURE-24**: annotations map to the Walmsley 2020 scheme through the shipped dictionary; sleep is diary-based.
- **NHANES**: hourly MIMS per valid minute, algorithm sleep hours, clock time from `PAXFTIME` and the 80 Hz sample index; HbA1c from GHB, adults only.
- **PTB-XL**: superdiagnostic classes from every diagnostic SCP statement; the official patient-disjoint folds (asserted).
- **CinC 2017**: 300 Hz to 100 Hz (polyphase), mV, non-overlapping 9 s segments plus one right-aligned end segment, so no segment is padded.

Adapters for the datasets added on 2026-12-12 (each is registered in `adapters/__init__.py`; details in the data cards):

- **DREAMT** (`dreamt.py`). Reads only the 64 Hz files. The IBI column is forward-filled on the 64 Hz grid, so beats are recovered from the held runs (a run that holds at most three equal intervals is split into beats; a longer run is an E4 dropout and keeps its first beat only). rhr, rmssd and sdnn come from these beats, activity and movement_var from ACC (counts / 64), skin_temp from TEMP. resp_proxy and tod_sin are NaN: there is no validated respiration estimate and no clock. Labels are the 30 s PSG stages, 5-min bins by the 6-of-10 rule; nights under 4 h of scored epochs are dropped. The [DREAMT data card](datasets/dreamt.md) reports the acquired subset and feature coverage.
- **Wearanize+** (`wearanize.py`, `wearanize_scores.py`). Reads the E4 arrays that `datasets/wearanize_extract.py` keeps from each Parquet night. rhr comes from BVP peaks (MAE 1.1 bpm against PSG ECG on 3 nights, against 2.4 for the E4 HR series). rmssd and sdnn stay NaN because BVP-derived RMSSD correlated with ECG at r = 0.46. Labels are ManualScores1. Bins are placed by sample index, never by the E4 start time in the JSON, which is hours off. 92 of the 100 nights have an E4.
- **PSGWatch** (`psgwatch.py`, `_geneactiv.py`). GENEActiv accelerometer only: activity, movement_var and tod_sin are observed, the five other E1 slots are NaN. One wrist per night (the non-dominant one) and one device per wrist. Labels are the 20 s PSG page tags; the 5-min bin rule is applied to 20 s pages. Used as an external test of models trained with heart-rate slots.
- **BIDSleep** (`bidsleep.py`). Apple Watch heart rate (bpm, binned) and acceleration, with the Dreem headband hypnogram after expert correction (`expert_label`) as label. This is an EEG-based reference, not PSG. rhr, activity, movement_var and tod_sin are observed; rmssd, sdnn, skin_temp and resp_proxy are NaN. Subject is the person, record the night. External only.
- **Stress-Predict** (`stress_predict.py`). Empatica E4 IBI, TEMP and ACC through the same `e4common` rules as WESAD. Class 1 is the Stroop, interview and hyperventilation tasks, class 0 baseline and relax; windows start 15 minutes into the recording. Protocol times come from `Time_logs.xlsx` and the tags.
- **LifeSnaps** (`lifesnaps.py`). Hourly Fitbit steps (`steps_per_min`), wrist temperature (`degC_rel`, baseline-relative), sleep-log hours (`fitbit_hours`) and 5-min HRV from the Mongo dump (reduced to a cache in `artifacts/cache/lifesnaps`). Hours with no value stay NaN; sleep is defined on worn hours only. rhr is always NaN (daily values only). Windows are 7 days from a local midnight with the next 24 h as target, stride 24 h.
- **Noise Holter** (`noise_holter.py`). Each lead of each segment is one ECG1 record, resampled 200 to 100 Hz and cut into non-overlapping 9 s windows (no padding). The label vector carries the expert grade (Clean, N1, N2), noise type, lead and event flags. It is a confirmation set; its grade is not an ECG1 rhythm class.
- **CinC 2011 set A** (`cinc2011.py`, with `challenge12.py`). 12 leads at 500 Hz resampled to 100 Hz, 10 s, one sample per record; label 0 acceptable, 1 unacceptable, from the organisers' lists. Dead leads are kept as recorded. Set B is never read.

## 4. Windows [`windows.py`]

Sleep: 5-min bins; a bin's label is the stage held by at least 6 of its 10 epochs. E2 tasks: per-minute values, 5-min bins (temperature and activity need at least 3 valid minutes); a window's label is the class holding at least 4 of the last bin's 5 minutes. Every window of a task has the same context length (E1 and E1eeg 24 bins, E2 and E2act 3 bins, E2cap 24 bins, stride 1 bin for sleep, 1 minute for E2, 15 minutes for E2cap) and NaN before it (D14). The networks read only the context.

The added tasks reuse these rules. E1multi and E2multi use the E1 and E2 window settings. E4fit (E4 head, LifeSnaps) takes 7 days of hourly rows from each local midnight, stride 24 h, and the mean of the next 24 rows as target for each observed channel; a window needs at least 50 percent of its 168 activity hours and 12 of the 24 target activity hours. Its windows overlap by 6 days, so folds are split by participant. E4fit declares alt units (`steps_per_min`, `fitbit_hours`, `degC_rel` in `configs/schema.json`); the scaler is fitted per unit group (D12), so Fitbit values are never mapped onto NHANES scales.

## 5. Splits and scaling [`splits.py`, `data.py`, `scaling.py`]

Subjects are shuffled with seed 1337 inside each stratum (dataset, plus the label for E3 and ECG1, which have one label per subject) and dealt round-robin into 5 folds. Inside a training fold, 15 percent of the subjects of each dataset form the validation set (seed 1337 + 1000 + fold). Subject disjointness of train, validation, test and external sets is asserted at run time. PTB-XL uses its official folds (1-8 train, 9 validation, 10 test). The robust scaler (median, IQR; SD if the IQR is 0) is fitted on the training subjects of each fold.

## 6. Missingness scenarios [`missingness.py`]

See `docs/DESIGN.md` section 7. Channel scenarios act on the channels a window has. Block and stale spans cover 40 percent of each channel's observed extent. Scenario randomness is seeded by (task, fold, set, scenario): every method and every seed is evaluated on identical inputs.

## 7. Models [`models.py`, `train.py`]

Causal TCN: optional strided causal stem (ECG tasks stride 8, E4 stride 4), residual blocks of two dilated causal convolutions (dilation 2^i, kernel 3, or 5 for ECG), ReLU, dropout 0.1, then the last time step concatenated with the temporal mean, a 32-unit hidden layer and the output layer. Hidden width 32; 4 levels (5 for ECG). Regression heads output a mean and a log-variance per target (Gaussian NLL, missing targets masked). Every model has fewer than 100,000 parameters.

Input per variant: A = scaled values with missing values set to raw zero; B = missing values set to the training median; C and CCD-SN = missing values set to 0 in scaled units plus the mask as extra channels.

Training: AdamW (lr 2e-3, weight decay 1e-3), batch 128 (256 for NHANES), gradient clipping at 2, up to 40 epochs (25 for ECG), early stopping on the validation objective (patience 6; 4 for ECG) under a fixed draw of the training scenarios. Each training batch draws one training scenario per sample. For CinC each epoch uses one random segment per record. CCD-SN adds a selection head on (features, per-channel observed fraction) and minimises selective risk + 32 (0.8 - coverage)^2 + 0.5 x full loss.

## 8. Selection scores [`selective.py`, `runner.py`]

- Own confidence: max softmax probability; for regression minus the mean predicted log-std over the target channels.
- Temperature scaling: one temperature fitted by LBFGS on validation logits.
- Presence gate: fraction of channels with any observation, ties broken by confidence.
- MC dropout: 10 stochastic passes of C.
- Deep ensemble: mean of C over 3 seeds (E2, E2act, ECG12, and the added E2multi, E4fit and E1multi).
- CCD-SN: the trained selection head.
- **CCD**: standardised features [max probability, margin, normalised entropy, observed fraction of each channel, fraction of channels present] (regression: [mean predicted log-std, coverage features]); logistic regression (regression: ridge on log absolute error) fitted on the validation subjects, each drawn 4 times under the training scenarios. If every validation prediction is correct, CCD falls back to max probability (counted in the results).

The CCD specification was fixed before the test folds were scored and was not changed afterwards.

## 9. Metrics and statistics [`metrics.py`, `stats.py`, `aggregate.py`]

Units are windows, except ECG1, where segment predictions and scores are averaged per record. Out-of-fold predictions are pooled over folds. Selective risk at coverage c: error rate (regression: MAE in robust-z units of the fold's scaler) of the c most confident units. AURC = mean risk over coverages 1/N to 1; E-AURC subtracts the AURC of an oracle ranking. 95 percent CIs: cluster bootstrap over subjects (1,000 resamples, seed 7) of the seed-averaged metric; method differences are computed on the same resamples (paired), with a two-sided percentile bootstrap p-value. The primary family uses 10,000 paired resamples and applies Holm correction to CCD minus C in AURC over the original nine tasks and their specified missingness scenarios.

## 10. Export [`export.py`]

The deployable model is C plus the CCD deferral model. It is rebuilt as a TensorFlow module from the PyTorch weights (scaler, crop, network, deferral features and logistic layer in one graph), converted to TFLite, checked for parity on 64 held-out windows under channel loss, and timed single-threaded with the LiteRT interpreter (300 calls after 30 warm-up calls). `artifacts/export/<task>/contract.json` documents inputs, slot order, units, scaler, classes and outputs.

## 11. Pooling comparison [`pooling.py`]

`mtmk pooling` answers whether training on the added datasets helps the original ones. Pairs are listed in `configs/tasks.json` key `pooling` (E2 with E2multi, E1 with E1multi). For every dataset both tasks hold, windows are matched by the content hash (`sha1`) of input and label in the build manifests, so base and pooled models are scored on identical windows; matched labels are asserted equal. For each shared dataset and scenario, accuracy and AURC of C and CCD are computed per seed on the out-of-fold predictions and averaged over seeds. The difference (pooled minus base) has a 95 percent CI from a subject-cluster bootstrap (2,000 resamples, seed 11). Datasets only in the pooled task, and its external datasets, are reported on their own with bootstrap CIs, without a base to compare against. Output: `results/pooling.json`. Both comparisons are in the [added-task results](RESULTS.md#8-added-datasets-2026-12-12).

## 12. CCD v2 on real sensor faults [`ccd2_real.py`]

Specification: `docs/PREREGISTRATION_CCD2_REAL.md`, frozen at tag `ccd2-real-prereg`. The CCD v2 method and the saved ECG1 and ECG12 models are unchanged. The data are recordings whose faults people graded: Noise Holter (ECG1; Clean, N1, N2 per lead-segment) and CinC 2011 set A (ECG12; acceptable or unacceptable per recording). No fault is simulated (scenario `full`), and none of these data was used for training or design.

**Endpoint.** For a contrast (faulty grade against clean grade) the AUROC of the deferral ranking, which is minus each method's confidence score, with the faulty grade as the positive class. Per seed, the scores of the fold models are averaged; windows are averaged into records; AUROC is computed per seed and averaged over seeds. The statistic is AUROC(CCD2) - AUROC(C). The 95 percent CI and the two-sided p come from a cluster bootstrap (patients for Noise Holter, recordings for CinC 2011; 10,000 resamples, seed 8). Three primary tests (Noise Holter N2 vs Clean, N1 vs Clean, CinC 2011 unacceptable vs acceptable), Holm-corrected; a test succeeds with Holm p < 0.05 and a gain of at least 0.02, and the hypothesis stands only if all three succeed. Secondary, without a confirmatory claim: the same contrasts on units with no missing input value (`complete`), the AUROC of every method, the share of missing input values as a reference ranker, C's probability of its own `noisy` class for ECG1, and fault-mask and unsupported-layout flag rates by grade.

**Blind order.** Each step is its own command, and files on disk enforce the order: `mtmk ccd2-real-build` writes inputs and grades to separate files; `mtmk ccd2-real-run` scores the inputs with every saved model and never reads grades; `mtmk ccd2-real-hash` writes the SHA-256 of every score file to `results/ccd2_real/score_hashes.json`, which is committed before the next step; `mtmk ccd2-real-eval` joins the grades.

**Hash check.** `evaluate` calls `verify_hashes` first. It stops with an error if `score_hashes.json` is missing or if any score file differs from its recorded hash, so a score file cannot change after the grades are known. Result: 1 of 3 tests pass (`docs/RESULTS_CCD2_REAL.md`).

## MTMK v2 teacher and edge student

The v2 benchmark uses the frozen v1 task data, subject folds, evaluation units and
missingness draws. Waveform conditioning marks long exact repeats as missing and
subtracts a mask-aware moving baseline. Wearable conditioning provides scaled
levels, within-window deviations and first differences with an observed-pair mask.
Training-fold data determine the scaler and ECG flatline threshold.

Masked reconstruction and a representation consistency objective initialize the
encoder. Auxiliary pools use compatible channel units and exclude validation,
test and external subjects. DREAMT contributes only to E1multi. The training
runner fits the high-capacity teachers on each fold's training subjects before
training the edge models. Classification distillation averages teacher class
probabilities at temperature 2. Regression distillation combines the teachers'
predictive means and variances. Students see corrupted masks and learn from
teacher targets computed with the original training masks. The edge baseline
uses the same architecture and supervised recipe without teacher targets.
Single-seed tasks have one teacher, following the frozen seed schedule.

The inner validation fold selects temperature, prior adjustment, deferral
coverage weight and sequence settings. For natural trajectories, the causal
filter uses current and past predictions and the offline smoother also uses
future predictions from the same record. Both are reported separately from the
single-window student. TFLite contains the conditioner, student, calibration
and deferral score. Sequence parameters are included in the export contract.

All distilled seeds within a fold share the same teacher ensemble targets.
Their seed spread therefore measures student fitting variability conditional
on that teacher ensemble. Test-set ensemble confidence uses the pooled
predictive distribution. Individual student confidence also uses its
validation-fitted coverage penalty.
