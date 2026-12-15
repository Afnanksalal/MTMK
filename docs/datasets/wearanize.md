# Wearanize+ OA PlugNPlay (Empatica E4 + PSG) -> E1

| At a glance | |
|---|---|
| Used for | E1multi, training |
| Access | Open (Radboud Data Repository, no account) |
| Licence | CC BY 4.0 |
| Download | `.venv/bin/python datasets/wearanize_extract.py --jobs 3`, then `.venv/bin/python -m mtmk.adapters.wearanize_scores` (or `make data-extra`) |
| On disk | 0.5 GB kept of 35 GB (each night is downloaded, checked, reduced and deleted) |
| Restrictions | Attribution. Cite the dataset and the paper below. Needs `pyarrow`. Do not use `download_core.sh wearanize` (abandoned full-release path). |
| Index | [All data cards](README.md), [sources and access](../../datasets/MANIFEST.md), [audit](../../datasets/AUDIT.md) |

Adapter: `src/mtmk/adapters/wearanize.py` (score helper: `wearanize_scores.py`). Dataset name
`wearanize`, root `data/wearanize`. Every number below was measured on the full 100-night release
with the scripts described at the end.

Role: E1multi `train` (D26). The adapter is registered as `wearanize`; the extractor and the score sidecar reader need `pyarrow`, declared in `pyproject.toml`.

## Source

- Wearanize+ OA, Radboud Data Repository, doi 10.34973/xrmf-5726 (collection DSC_wrnzpoa_t0000925a_195_v1),
  release v1.1 (2026-07-17), folder `Wearanize+_OA_PlugNPlay_Parquet_v1.1`.
- Paper: Sikder N, et al., Sleep Advances 2025, doi 10.1093/sleepadvances/zpaf094. Channel docs:
  https://github.com/Niloy333/Wearanize_plus. Cite both the dataset and the paper.
- Licence: CC BY 4.0 (attribution; `LICENSE.txt` is stored with the data).
- Participants: healthy adults aged 18-39 (full release N=130, 89 F / 41 M, mean 23.2 y), one
  at-home night each, recorded with SOMNOscreen plus PSG (Mentalab Explore Pro for a few),
  Zmax headband, Empatica E4 and ActivPAL. The PlugNPlay subset has 100 participants.

## Downloaded

100 Parquet nights (200-450 MB each) fetched and SHA-256 verified one at a time by
`datasets/wearanize_extract.py`, reduced to `<Night>.npz` + `<Night>.json`, then deleted. Kept: E4
ACC (32 Hz), BVP (64 Hz), EDA, TEMP (4 Hz), HR (1 Hz), ActivPAL, score tracks, per-device metadata.
Skipped: Zmax EEG/PPG and all PSG signals (no E1 head uses them).

The 100 nights on disk were extracted by extractor version 1, which stopped at the first device row
with score tracks and so missed the ManualScores. `wearanize_scores.py` adds `<Night>.scores.npz`
(ManualScores1/2, Usleep; 100 files) read by HTTP range requests of the `SleepScores` column only
(about 1 MB per night, no SHA check of the whole Parquet; the Parquet footer and page structure are
validated by pyarrow, and each track length equals the E4 duration / 30 s on all 92 E4 nights).
**Why:** in the Parquet the score tracks are split over device rows (Zmax row: Dreamento tracks,
SOMNOscreen row: ManualScores1/2 and Usleep). Extractor version 2 (`EXTRACTOR_VERSION` in
`datasets/wearanize_extract.py`) collects the tracks from every device row into the night file
(`score_<name>` arrays), and nights extracted by version 1 count as complete once their sidecar exists.
The adapter prefers a `score_ManualScores1` array in the night file, then falls back to the sidecar,
and raises `FileNotFoundError` if neither exists. Nothing is skipped silently.

## Layout

`data/wearanize/<Night>.npz|json|scores.npz`, night id `Sub007s1` = participant 007, session 1.
Subject = `Sub007` (the person); `record` = the night. All 100 nights are session 1, so subject and
night coincide here.

## Inventory (measured)

| | nights |
|---|---|
| in release | 100 |
| with an E4 recording (`has_e4`) | 92 |
| **without an E4 (no samples, counted here)** | **8** |
| E4 nights shorter than 4 h (`MIN_NIGHT_H`) | 0 |
| usable E4 nights = subjects returned by `subjects()` | 92 |
| nights without ManualScores2 (label unaffected) | 4 (2 with E4) |

Windows (context 24 bins, stride 1, label = last bin): 6452 from 92 subjects.
Class counts: wake 379 (5.9 %), light 3659 (56.7 %), deep 894 (13.9 %), REM 1520 (23.6 %).
Wake is rare because the recordings are truncated to the Zmax lights-out/lights-on window.

## Channel to slot mapping (task E1, step 300 s)

| Slot | Source | Rule |
|---|---|---|
| rhr | E4 BVP, 64 Hz | `ppg.detect_peaks` -> `hrv.from_peaks` -> `hrv.window_stats` per 5-min bin (>= 10 beats, median-IBI HR, project cleaning), `clip_to_range` 30-200 bpm |
| activity | E4 ACC | counts / 64 = g (`E4_ACC_COUNTS_PER_G`); mean ENMO per bin; bin needs >= 50 % of its 9600 samples |
| movement_var | E4 ACC | variance of the acceleration norm (g^2), same count rule |
| skin_temp | E4 TEMP | zeros -> NaN; per-minute mean with the `e4common` rule (jumps > 0.5 degC/min dropped); 5-min mean of >= 3 minutes; 28-40 degC |
| tod_sin | PSG start clock | `SignalStartDateTime` of the SOMNOscreen row + bin centre; `binning.clock_features` |
| rmssd, sdnn | none | **NaN**, see below |
| resp_proxy | none | NaN: not derived (no respiration channel kept; BVP-derived respiration was not attempted) |

`binning.check_g` asserts the median acceleration norm is within 0.9-1.1 g on the valid samples.

### Why rmssd and sdnn are NaN, and why rhr is not the E4 HR

The release has no IBI array. Beat intervals from BVP were tested against simultaneous PSG ECG
(SOMNOscreen "ECG 2", 256 Hz, Pan-Tompkins `ecg.detect_r_peaks`, same `hrv.window_stats` rules) on
3 nights (Sub005, Sub009, Sub020; 257 five-minute bins), fetched by range request for this test
only and not stored:

| quantity (5-min bins) | n bins | r vs ECG | bias (BVP - ECG) | MAE |
|---|---|---|---|---|
| HR from BVP peaks (project PPG code) | 257 | 0.90 | - | 1.13 bpm |
| HR from the E4 `HR` series (mean, >= 150 valid s) | about 255 (99.2 % of 257) | 0.57 | +1.2 bpm | 2.35 bpm |
| RMSSD from BVP peaks | 213 | 0.46 | +33.5 ms (median ECG 43 vs BVP 74 ms) | 33.8 ms |
| SDNN from BVP peaks | 213 | 0.83 | +13.1 ms | - |

Per night the RMSSD bias was +22, +56 and +19 ms. Sub-sample peak interpolation and two other
pass-bands (0.5-4 Hz, 0.7-3.5 Hz) gave RMSSD r 0.48-0.60 with bias +15 to +32 ms: still not
credible, and tuning on three nights would be overfitting, so the project detector is kept
unchanged and RMSSD and SDNN stay NaN (SDNN is correlated but systematically inflated). The BVP
heart rate is clearly the better rhr source, so it is used instead of the E4 `HR` series.
All-bins BVP RMSSD (median 74 ms, 5-95 % 36-138 ms over 2009 bins of 20 nights) would have looked
plausible without the ECG reference, which is why the reference was needed.
Limits: 3 nights, one device, no ECG-quality gating of the reference.

## Labels

- `ManualScores1`, the release's stated ground truth (README: "would be considered the ground truth
  for most studies"). 30 s epochs, codes -1 artifact, 0 W, 1 N1, 2 N2, 3 N3, 4 REM.
- Map: W 0, N1+N2 light 1, N3 deep 2, REM 3, artifact -1 (no merging of N4: AASM has none).
- 5-min bin label: class with >= 6 of 10 epochs (`sleepcommon.bin_labels`), else unlabelled.

### Label noise: scorer 1 vs scorer 2 (measured, 96 nights with both tracks)

| level | n | Cohen's kappa | raw agreement |
|---|---|---|---|
| 30 s epochs, 5 classes (W, N1, N2, N3, REM) | 90 782 epochs | 0.698 | 0.784 |
| 30 s epochs, 4 classes (task mapping) | 90 782 epochs | 0.741 | 0.831 |
| 5-min bins, 4 classes (task labelling rule) | 8375 bins | 0.820 | 0.885 |

Kappa pooled over all epochs/bins where both scorers have a valid label. Per-night 5-min kappa:
median 0.823, IQR 0.753-0.894 (96 nights). This is the human ceiling on the training labels.

## Time base and alignment

- PlugNPlay is synchronised and truncated: all E4 channels, the ActivPAL and the score tracks cover
  the same span. Measured on all 92 E4 nights: samples / sampling rate equals `SignalDurationSec` equals
  30 s x number of score epochs for every channel; zero nights differ.
- **The JSON `SignalStartDateTime` of the E4 is not the array start.** It is the untruncated device
  start: the PSG start is 1.0 to 33.2 h (median 25.7 h) after the declared E4 start on all 90 nights
  where both parse, and the two E4 sampling-rate groups differ by 10 s. Using it would misplace the
  data by hours to more than a day, so the adapter ignores it. Bins are placed by sample index from
  the common start.
- **Explicit offset handling.** Where the E4 had not started when the PSG did, the Parquet is
  zero-padded. Found by scanning all E4 nights: one night (Sub013s1) has 2361 s of leading padding;
  no night has trailing padding above 25 s. The adapter converts all-zero accelerometer triplets,
  TEMP == 0 and BVP zero runs >= 1 s to NaN (never to a value). The affected bins are NaN; nothing
  is shifted. If an E4 array were shorter than the scores the tail would be NaN by construction
  (unit-tested).
- Independent check of index alignment (statistical, not proof): correlation of 30 s E4 movement
  (log mean jerk) with the PSG wake indicator across lags of +-60 min, 92 nights. Peak within +-2
  epochs (1 min) in 63 nights; lag-0 correlation above 2 standard deviations of the |lag| >= 10 min
  background in 68. Of the 22 nights with a peak beyond +-10 epochs, only one has a peak
  correlation above 0.4 (median peak 0.26): they are weak-signal nights, not evidence of an offset.
- **Clock for tod_sin.** `SignalStartDateTime` of the SOMNOscreen row is assumed to be local wall
  time (Europe/Amsterdam): of the 90 parsed start times, 75 fall between 19:46 and 23:50 and 15 between 00:00 and
  06:37, which fits bedtimes (the latest, 06:37, is unusual and unexplained), and the data were
  collected in Nijmegen. This is an assumption; the device clock is not documented
  as local. The 2 Mentalab nights (Sub115, Sub124) have no SOMNOscreen row, so their `tod_sin`
  is NaN. A DST change inside a night (2023-10-29, 2024-03-31) shifts the later bins by 1 h at most; ignored.

## Coverage (measured, labelled bins of the 92 usable nights)

Mean per-night share of labelled 5-min bins with a value: rhr 0.993 (worst night 0.778),
activity 0.999 and movement_var 0.999 (worst 0.921), skin_temp 0.997 (worst 0.908), tod_sin 0.978
(1.000 except the 2 Mentalab nights). rmssd, sdnn, resp_proxy: 0.

Natural missingness: E4 acceleration invalid for 0.08 % of samples overall (the padding night
contributes most); BVP flat-zero runs of >= 1 s are absent on almost every night (median 0 s per night); the padding
night is the only large case (2361 s). Isolated single zero samples are normal waveform crossings and are kept.

## Decisions

- Label ManualScores1 only; ManualScores2 and Usleep are used for the noise numbers (no leakage into
  inputs).
- One window label rule shared with HMC/SleepAccel (`night_windows`, 6 of 10 epochs).
- rhr from BVP peaks, not from the E4 HR: numbers above.
- rmssd/sdnn NaN: numbers above. Revisit if an IBI source or a better PPG detector becomes available.
- Nights without E4 are counted but give no samples; they are not in `subjects()`.
- Raw `HR`, `EDA` and ActivPAL are unused by E1.

## How the numbers were produced

Ad-hoc scripts run against the real data (not part of the repo): inventory, kappa, coverage and
window counts via the adapter functions (`night_samples`, `night_series`, `read_scores`); alignment
scan with the movement/wake lag correlation and zero-padding scan; ECG-vs-BVP comparison with
range-requested ECG. Reproduce the sidecars with `python -m mtmk.adapters.wearanize_scores`.

## BIDS sidecars

`data/wearanize/bids_sidecars/` holds the 474 small BIDS files (per-subject `channels.tsv`/`.json`, `eeg.json`, eegFloss artifact tables, `participants.tsv`) that the first, abandoned full download had fetched from the EDF release. All match the publisher MANIFEST.txt. No adapter reads them; they document the channels.
