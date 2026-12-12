# Methods

Everything below is implemented in `src/mtmk/` and parameterised by `configs/`. Section numbers in brackets point to the code.

## 1. Data

Twelve public datasets (thirteen downloads: NHANES accelerometry and NHANES labs are separate), downloaded by `datasets/download_core.sh` with checksum verification where the publisher provides it (`data/STATUS.txt`, `datasets/AUDIT.md`). No dataset requires a data-use agreement. Raw data are never committed.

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

## 4. Windows [`windows.py`]

Sleep: 5-min bins; a bin's label is the stage held by at least 6 of its 10 epochs. E2 tasks: per-minute values, 5-min bins (temperature and activity need at least 3 valid minutes); a window's label is the class holding at least 4 of the last bin's 5 minutes. Every window of a task has the same context length (E1 and E1eeg 24 bins, E2 and E2act 3 bins, E2cap 24 bins, stride 1 bin for sleep, 1 minute for E2, 15 minutes for E2cap) and NaN before it (D14). The networks read only the context.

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
- Deep ensemble: mean of C over 3 seeds (E2, E2act, ECG12).
- CCD-SN: the trained selection head.
- **CCD**: standardised features [max probability, margin, normalised entropy, observed fraction of each channel, fraction of channels present] (regression: [mean predicted log-std, coverage features]); logistic regression (regression: ridge on log absolute error) fitted on the validation subjects, each drawn 4 times under the training scenarios. If every validation prediction is correct, CCD falls back to max probability (counted in the results).

The CCD specification was fixed before the test folds were scored and was not changed afterwards.

## 9. Metrics and statistics [`metrics.py`, `stats.py`, `aggregate.py`]

Units are windows, except ECG1, where segment predictions and scores are averaged per record. Out-of-fold predictions are pooled over folds. Selective risk at coverage c: error rate (regression: MAE in robust-z units of the fold's scaler) of the c most confident units. AURC = mean risk over coverages 1/N to 1; E-AURC subtracts the AURC of an oracle ranking. 95 percent CIs: cluster bootstrap over subjects (1,000 resamples, seed 7) of the seed-averaged metric; method differences are computed on the same resamples (paired), with a two-sided percentile bootstrap p-value. Primary family: CCD - C in AURC for every task and missingness scenario on the held-out subjects, Holm-adjusted.

## 10. Export [`export.py`]

The deployable model is C plus the CCD deferral model. It is rebuilt as a TensorFlow module from the PyTorch weights (scaler, crop, network, deferral features and logistic layer in one graph), converted to TFLite, checked for parity on 64 held-out windows under channel loss, and timed single-threaded with the LiteRT interpreter (300 calls after 30 warm-up calls). `artifacts/export/<task>/contract.json` documents inputs, slot order, units, scaler, classes and outputs.
