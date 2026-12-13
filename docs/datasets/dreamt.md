# DREAMT 2.2.0 (E1 adapter `dreamt`)

## Source and licence
- Wang et al., *DREAMT: Dataset for Real-time sleep stage EstimAtion using Multisensor wearable Technology*, PhysioNet, version 2.2.0. https://physionet.org/content/dreamt/2.2.0/ (DOI and the citation text to be copied from the project page into the paper; the page was not re-fetched when this card was written).
- Licence: PhysioNet Restricted Health Data License 1.5.0 (credentialed access). The licence forbids re-identification and sharing of access. This repository therefore holds no DREAMT values, rows, fixtures or per-subject numbers. Unit tests use synthetic frames; results may report pooled aggregates only.
- Role: E1multi `train`, pooled with SleepAccel, HMC and Wearanize+ (`configs/tasks.json`, D26). The adapter is registered as `dreamt`.

## Downloaded / skipped
- **Status: download pending.** The transfer is running through `datasets/physionet_queue.sh` (PhysioNet caps throughput per host, D32), so `data/dreamt` does not exist yet and `mtmk check-data` fails for it until the checksums pass. E1multi is not trained, and no result for it exists.
- To be downloaded: `data_64Hz/S0xx_whole_df.csv` (100 participants), `participant_info.csv`, `Metadata.txt`, `LICENSE.txt`, `CHECKSUMS.sha256`.
- Skipped: `data_100Hz/` (about 93 GB: the E4 channels resampled, plus PSG channels that are not wearable inputs and not allowed as E1 features; D27).
- The adapter reads only `data_64Hz`. `participant_info.csv` (age, BMI, AHI) is not used, so no clinical covariate reaches the model.

## File layout (64 Hz files)
Columns used: `TIMESTAMP, IBI, TEMP, ACC_X, ACC_Y, ACC_Z, Sleep_Stage`. Read with explicit dtypes (float32 signals, category stage) and `usecols`, so the ~140 MB files load in about a second. Not used: BVP, EDA, HR, and the event columns (`Obstructive_Apnea`, `Central_Apnea`, `Hypopnea`, and `Multiple_Events`, which Metadata.txt calls `Mixed_Apnea`).

## Time base
`TIMESTAMP` is seconds from the start of the recording, shifted to 0, on an exact 1/64 s grid (verified by the adapter; an irregular grid raises). There is no absolute clock, so `tod_sin` is NaN for every window. Bin `i` spans `[300 i, 300 (i+1))` s from the file start.

## Channel to slot mapping
| Slot | Source | Unit / conversion | Rule |
|---|---|---|---|
| rhr | IBI | bpm = 60 / median in-range IBI | `hrv.from_ibi` + `window_stats`, >= 10 beats per 5-min bin |
| rmssd | IBI | ms | adjacent valid beats only, `hrv` cleaning rules |
| sdnn | IBI | ms | same |
| activity | ACC | mean ENMO, g (counts / 64) | 1-min means as in `e4common.minute_series`, then mean of >= 3 finite minutes per bin |
| movement_var | ACC | variance of the norm, g^2 | at least half the bin's samples |
| skin_temp | TEMP | degC | 1-min means, `e4common` spike rule (jump > 0.5 degC/min -> NaN), >= 3 minutes per bin |
| resp_proxy | none | NaN | no validated PPG-derived respiration estimator in the repository; wrist PPG here is motion-contaminated |
| tod_sin | none | NaN | no clock time |

Unit facts checked on the real files (aggregate statements only):
- ACC: counts of 1/64 g, 32 Hz held on the 64 Hz grid. The median norm after dividing by 64 is about 1.0 g, inside `schema.acc_g_bounds()`, enforced with `binning.check_g`.
- IBI: stored in **seconds**, not ms as Metadata.txt states. `ibi_to_seconds` accepts either unit by the median and refuses anything else.
- IBI is **forward-filled** on the 64 Hz grid (about 99.8 % of rows non-null). A new value therefore marks a beat that closes that interval, and the held run length equals the next interval (checked: the run length matches the next value to within one 1/64 s sample in about two thirds of runs). `beats_from_held_ibi` recovers beats:
  - a run of value v followed by value w with length (k-1) v + w, k = 2..3 (tolerance 0.2 v), holds k beats of equal quantised interval (E4 IBI is quantised to 1/64 s, so equal neighbours are common); they are placed v apart;
  - any other long run is an E4 dropout (the E4 withholds IBI during motion). Only its first beat is kept; the next beat is then non-adjacent for RMSSD. Nothing is interpolated.
- Sanity check on a development file: rhr from the recovered beats differs from the HR column by a median of about 0.2 bpm.
- Caveat: IBI comes from wrist PPG (E4 beat detector), quantised to 15.6 ms, so RMSSD/SDNN are biased against ECG-derived values in HMC. This is a known measurement shift, not corrected.

## Labels
`Sleep_Stage`: P (preparation, before PSG start), W, N1, N2, N3, R, Missing. 30 s PSG epochs; the epoch grid starts where the leading P rows end (verified: stage changes sit on multiples of 30 s from that point, not from t = 0). The label is read at each epoch centre, then 5-min bins use `sleepcommon.bin_labels` (>= 6 of 10 epochs agree). Mapping: W 0, N1/N2 1 (light), N3 2 (deep), R 3 (REM); P and Missing -1 (never a label). N4 does not occur.

The P period is long (about 2.5 h in each of the first partial files; the whole-file fraction must be re-measured). Wrist data from P rows can appear inside the 2 h context of a labelled window; this is real data and is kept.

A night qualifies when it has at least 4 h of scored epochs (`sleepcommon.long_enough`). No participant is dropped otherwise; those that fail return no samples and must be counted in the report.

## Cohort and distribution shift
Adults referred for a sleep study, many with obstructive sleep apnoea (Sleep_Disorders column of participant_info). Compared with SleepAccel (volunteers, Apple Watch) and HMC (clinical PSG, ECG only), DREAMT differs in device (E4 PPG/ACC at 64 Hz), disease mix (OSA, fragmented sleep, more wake and N1) and recording length. Pooled training therefore mixes a clinical-referral wearable cohort with others; report E1 results with and without DREAMT in training before drawing conclusions.

## Natural missingness and coverage
**Not yet measured on complete files**: no DREAMT file had finished downloading when this card was last updated (all were `.part`, and the last row of each was truncated). Indicative numbers from two partially downloaded files longer than 1 h, over labelled 5-min bins only, are not evidence: rhr/rmssd/sdnn finite in about half of the bins, activity/movement_var/skin_temp in nearly all, resp_proxy and tod_sin never. Heart-rate-derived slots are missing mainly where the E4 withheld IBI during movement.

To fill in once `data/dreamt` exists (run from the repo root, aggregates only, do not paste per-subject output into the repository):

```python
import numpy as np
from mtmk import config
from mtmk.adapters import dreamt
from mtmk.adapters.sleepcommon import long_enough

task = config.load("E1")
n_ok = 0
lab = np.zeros(4, int)
cov = []
for s in dreamt.subjects():
    r = dreamt.night(task, dreamt.read_frame(s), s)
    if r is None or not long_enough(r[2]):
        continue
    n_ok += 1
    m = r[1] >= 0
    lab += np.bincount(r[1][m], minlength=4)
    cov.append(np.isfinite(r[0][m]).mean(0))
print(len(dreamt.subjects()), n_ok, lab, np.mean(cov, 0).round(2))
```

## Decisions
1. Use the 64 Hz files only: they hold exactly the wearable streams and avoid PSG channels.
2. IBI, not the HR column, for rhr/rmssd/sdnn (the adapter design), recovered from held values because no beat times are stored.
3. Beat recovery limited to k <= 3 equal-interval beats per run; longer runs are treated as dropouts rather than invented beats.
4. `check_g` and the timestamp-grid check raise instead of silently producing wrong units.
5. resp_proxy and tod_sin NaN, with reasons above.
6. Subject = participant (one night each); `record` = subject.
