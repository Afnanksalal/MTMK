# LifeSnaps (Fitbit Sense, free-living) data card

| At a glance | |
|---|---|
| Used for | E4fit, training |
| Access | Open (Zenodo) |
| Licence | CC BY 4.0 |
| Download | `./datasets/download_core.sh lifesnaps` |
| On disk | 9.1 GB unpacked |
| Restrictions | Attribution. Cite the Scientific Data paper and the Zenodo record. Building E4fit needs `pymongo` (declared in `pyproject.toml`). Anonymised, no diagnostic labels. |
| Index | [All data cards](README.md), [sources and access](../../datasets/MANIFEST.md), [audit](../../datasets/AUDIT.md) |

Adapter: `src/mtmk/adapters/lifesnaps.py` (dataset name `lifesnaps`). Task: E4 variant `E4fit` (`configs/tasks.json`; alt units `steps_per_min`, `fitbit_hours` and `degC_rel` in `configs/schema.json`). Results: `docs/RESULTS.md` section 8.

## Source

- Yfantidou S, Karagianni C, Efstathiou S, Vakali A, Palotti J, Giakatos DP, Marchioro T, Kazlouski A, Ferrari E, Girdzijauskas S. LifeSnaps: a 4-month multi-modal dataset capturing unobtrusive snapshots of our lives in the wild. Scientific Data 2022. Zenodo record 7229547 (version 4, 2022-07-13), DOI 10.5281/zenodo.7229547.
- Licence: CC BY 4.0 (attribution required; cite the paper and the Zenodo record).
- Integrity: `rais_anonymized.zip` md5 `726afe263ab4b900a721eac19b2ca13a` (verified against the Zenodo record by the downloader, `datasets/download_core.sh`).
- 71 participants, Fitbit Sense, about four months in 2021 (CSV dates 2021-04-08 to 2022-01-22; per-participant spans differ). All timestamps are local wall-clock time (Zenodo description), so the hour of day is a real time of day. No time-zone field exists; a travelling participant would carry a shifted clock (not detectable).
- Public, anonymised; no diagnostic labels. Nothing here is a diagnosis.

## What was used and what was skipped

| Part | Used | Why |
|---|---|---|
| `csv_rais_anonymized/hourly_fitbit_sema_df_unprocessed.csv` (159,508 rows, 71 ids) | columns `id, date, hour, steps, bpm, temperature` | hourly steps, heart-rate presence, wrist temperature |
| `mongo_rais_anonymized/fitbit.bson` (9.7 GB, 71.3 M documents) | `sleep` (4,141 documents, 3,834 distinct logs, 69 participants) and `Heart Rate Variability Details` (220,512 five-minute rows, 43 participants) | the CSV has no hourly sleep and no hourly HRV |
| `daily_fitbit_sema_df_unprocessed.csv` | not used | daily values (resting HR, nightly temperature, daily RMSSD, SpO2) cannot enter an hourly slot |
| `sema.bson`, `surveys.bson`, `scored_surveys/` | not used | ecological momentary assessments and questionnaires, not needed for E4 |
| mongo `heart_rate` (48.7 M), `calories`, `steps`, `distance`, `Wrist Temperature` (4.4 M per-minute), `estimated_oxygen_variation` | not used | the hourly CSV already carries steps, mean bpm and hourly mean temperature (checked below); oxygen variation is an infrared/red ratio, not SpO2 percent |

The mongo pass reads only the 160-byte header of each document and decodes just the two wanted types (about 4 minutes). Result is cached as `artifacts/cache/lifesnaps/{sleep,hrv}.csv.gz` with a size/mtime signature; the cache is rebuilt when the source file changes. Needs `pymongo` (module `bson`), declared in `pyproject.toml`.

## Layout and time base

Hourly CSV: one row per participant, date and hour (0 to 23). The adapter builds a regular wall-clock grid from each participant's first to last CSV date (24 rows per day, no DST handling, so a DST day still has 24 rows and the missing or repeated local hour is just NaN or a duplicate). Hours without a CSV row are NaN. Exact duplicate rows (one participant repeats some hours) are dropped. Mongo timestamps are the same local time, so sleep and HRV align to the grid by simple flooring. Windows start at every local midnight.

## Channel to slot mapping (E4 head, 168 x 6)

| Slot | Source | Unit tag (task `units`) | Conversion | Missing when |
|---|---|---|---|---|
| activity | CSV `steps` | `steps_per_min` (new, range 0 to 250) | steps in the hour / 60 | CSV has no step value for the hour (no zero fill) |
| sleep_duration | mongo sleep logs | `fitbit_hours` (new, range 0 to 1) | hours asleep inside the clock hour, 30 s resolution | hour not worn (no step value, no bpm, no covering sleep log) |
| rmssd | mongo HRV details | `ms` (registry unit, no override) | mean of 5-min RMSSD with coverage >= 0.5, at least 3 values in the hour, values outside 5 to 250 ms dropped | not asleep, or too few valid values |
| skin_temp | CSV `temperature` | `degC_rel` (new, range -12 to 8) | none; deviation from the wearer's baseline in degC | no wrist-temperature minutes in the hour |
| rhr | none | `bpm` | none | always (see below) |
| circadian | local hour at row start | `0to1` | (1 + sin(2 pi h / 24)) / 2 | never |

Decisions and reasons:

- **Steps are not MIMS.** NHANES `mims_per_min` and Fitbit steps per minute are different quantities with no validated conversion, so a separate unit tag is used and a model trained on one must not be fed the other.
- **Calories are not used as activity.** The `calories` column is present in 99.7 percent of rows because it includes the basal rate. It does not tell worn from not worn.
- **Steps NaN with heart rate present** occurs in 3,796 of 159,438 hours (2.4 percent), concentrated at 00:00 to 05:00. These may be zero-step hours that Fitbit did not log. The adapter keeps them NaN (never zero fill). Effect: activity means over observed hours are slightly biased upward.
- **Hourly temperature** was verified against the per-minute mongo `Wrist Temperature` for one participant: the CSV value equals the hourly mean of the minute values (1,484 hours, median absolute difference 0). It is a deviation from a Fitbit-computed baseline (values -10.0 to +5.0, diurnal pattern, lowest in the afternoon), not an absolute temperature, hence its own unit. The absolute nightly skin temperature (about 34 degC) is daily only and not used. The CSV gives no minute count per hour, so an hour with a single minute is possible.
- **Sleep** follows the Fitbit rules: for `stages` logs, asleep is light + deep + rem minus the `shortData` wake bouts; for `classic` logs, asleep is `asleep` only (restless counts as not asleep). Checked against the logs' own `minutesAsleep` on all 4,141 documents: mean difference -0.04 min (stages) and -0.24 min (classic). Naps are included. It is a wearable estimate, never a PSG label.
- **Sleep is defined on worn hours only.** A worn hour with no sleep log is 0 (awake). Check: of 3,610 nights where at least 5 of the hours 00:00 to 07:00 were worn, 187 (5.2 percent) have under 1 h of logged sleep (watch worn but no sleep detected or synced); they are scored as awake. On fully worn days the median is 6.8 h asleep.
- **Resting heart rate (rhr) is daily only** (`resting_hr` in the daily CSV, `resting_heart_rate` in mongo, one value per day). An hourly slot cannot carry a daily value without inventing hourly values, so rhr stays NaN. Hourly mean bpm exists but is not a resting value, and deriving a resting value (for example a low percentile) would be an own definition, not a Fitbit measurement. Not done.
- **rmssd is recorded during sleep only.** About 11 percent of hours carry a value, concentrated in the night, and 28 of 71 participants have none. Daily RMSSD (`Daily Heart Rate Variability Summary`) is daily only and not used.
- **SpO2** is not an E4 slot; Fitbit gives only a daily average (and an infrared/red ratio per minute), so it is not mapped.
- **sdnn, resp_proxy** are not in the E4 head.

## E4 windows and target

7 days (168 hourly rows) from a local midnight, target = mean of the next 24 rows per measured channel (activity, sleep_duration, rmssd, skin_temp); rhr and circadian have no target. Stride 24 h, so consecutive windows overlap by 6 days. This is not independent data; splitting is by participant (subject id = participant `id`; the night/day is in `record` = date of the target day), so no leakage across folds.

Keep rule (NHANES parity): at least 50 percent of the 168 input activity hours observed and the target activity mean exists (at least 12 of 24 target hours). Other targets need 12 observed hours, except rmssd which needs 3 (sleep only).

Windows on the real data: 7,054 possible, **3,513 kept** from **67 of 71 participants** (per participant: min 1, quartiles 42 / 55 / 61, max 225 windows). Observed fraction of the input slots in kept windows: activity 0.87, sleep_duration 0.89, skin_temp 0.74, rmssd 0.20, rhr 0, circadian 1. Target present: activity 1.00 (by rule), sleep_duration 1.00, skin_temp 0.82, rmssd 0.63.

## Natural missingness (measured on the real data)

Counts are hours on the grid. Enrolment span = first to last CSV date per participant (181,224 hours); active span = first to last worn hour (130,345 hours), which removes lead-in and drop-out tails. 21,786 grid hours have no CSV row at all (12 percent of the enrolment span; one participant has rows for only 34 percent of its span).

Missing fraction per slot:

| Slot | Enrolment span pooled | Active span pooled | Active span per participant: min / Q1 / median / Q3 / max | Participants with no value |
|---|---|---|---|---|
| worn (any signal) | 0.464 | 0.255 | 0.00 / 0.04 / 0.14 / 0.36 / 0.87 | 0 |
| activity (steps) | 0.486 | 0.286 | 0.00 / 0.06 / 0.18 / 0.39 / 0.96 | 0 |
| sleep_duration | 0.464 | 0.255 | 0.00 / 0.04 / 0.14 / 0.36 / 0.87 | 0 |
| skin_temp | 0.588 | 0.427 | 0.01 / 0.12 / 0.33 / 0.75 / 1.00 | 10 |
| rmssd | 0.888 | 0.845 | 0.62 / 0.72 / 0.82 / 1.00 / 1.00 | 28 |
| rhr | 1 | 1 | 1 | 71 (by design) |

Calendar days: of 7,551 participant-days, 35.6 percent have no worn hour, 42.9 percent have fewer than 12 worn hours, 34.2 percent are fully worn (24 of 24).

Gap-length structure (active span). Gap = maximal run of consecutive missing hours. Share of all missing hours that lie in gaps of length (hours):

| Slot | gaps | median gap (h) | 1 | 2-3 | 4-11 | 12-23 | 24-71 | 72-167 | >= 168 |
|---|---|---|---|---|---|---|---|---|---|
| worn / sleep_duration | 2,758 | 5 | 0.02 | 0.04 | 0.25 | 0.14 | 0.13 | 0.11 | 0.31 |
| activity | 4,282 | 2 | 0.06 | 0.04 | 0.21 | 0.13 | 0.15 | 0.10 | 0.31 |
| skin_temp | 1,371 | 4 | 0.01 | 0.01 | 0.03 | 0.01 | 0.19 | 0.13 | 0.63 |
| rmssd | 2,577 | 16 | 0.00 | 0.00 | 0.00 | 0.31 | 0.10 | 0.04 | 0.55 |

(Class edges are 1, 2, 4, 12, 24, 72, 168 h; share is of the missing hours, not of the gaps.) Reading: short gaps (under 4 h: sync loss, brief removal) are a small part of the missing hours; most missing hours sit in multi-hour to multi-day non-wear (nights charging, days off, week-long stretches). Heart-rate-based channels follow the same wear pattern; wrist temperature has additional gaps (about 10 participants have none, cause not documented) and HRV is recorded during sleep only.

Reproduce: `lifesnaps.coverage_report()` and `lifesnaps.window_report()` (after the cache exists). The numbers above come from one run on the downloaded files.

## Role and trade-off for E4

- **E4 `external` (train NHANES, test LifeSnaps) is invalid as is**: activity (MIMS vs steps), sleep_duration (NHANES algorithm vs Fitbit sleep log) and skin_temp (absent in NHANES, relative in LifeSnaps) have different units, and the model's per-unit-group scaler (DECISIONS D12) would map them to the same z-scale without meaning. NHANES also has no rmssd or skin_temp, so only two target channels would be shared.
- **Its own task `E4fit` with `train` role** (in `configs/tasks.json`) and units override `{activity: steps_per_min, sleep_duration: fitbit_hours, skin_temp: degC_rel}`. It evaluates the same question (next-day mean from 7 days under missingness) on real free-living missingness with 67 participants and subject-grouped 5-fold cross-validation. Cost: a smaller cohort than NHANES, overlapping windows (the effective sample is closer to the participant-weeks than to 3,513), healthy-volunteer and European sample, and a different device.
- If a cross-dataset claim is wanted later, it needs a separately validated mapping and is not provided here.

## Known quality issues

- The wear definition is inferred (a value or a sleep log), not a recorded flag.
- Steps hours with bpm but no steps (see above), temperature hours without a minute count, and sleep scored 0 on worn nights without a log are the main sources of label noise.
- Windows overlap; participants contribute 1 to 225 windows (median 55), so weighting by participant may be wanted in reporting.
- One participant repeats rows, one has rows for only a third of its span.
