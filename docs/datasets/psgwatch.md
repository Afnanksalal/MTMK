# PSGWatch data card

| At a glance | |
|---|---|
| Used for | E1multi, external shift test (never trained on) |
| Access | Open (University of Warsaw Dataverse, no account) |
| Licence | CC BY 4.0 |
| Download | `./datasets/download_core.sh psgwatch` (needs `.venv/bin/python`, as the script lists files through it) |
| On disk | 6.1 GB (65 GB raw PSG skipped) |
| Restrictions | Attribution. Cite the dataset DOI and the associated paper. |
| Index | [All data cards](README.md), [sources and access](../../datasets/MANIFEST.md), [audit](../../datasets/AUDIT.md) |

Adapter: `src/mtmk/adapters/psgwatch.py` (reader: `_geneactiv.py`). Dataset name `psgwatch`, root `data/psgwatch`. Task: E1multi, external (E1 input layout, accelerometer-only).

Role: E1multi `external` (accelerometer-only shift test, D26). The adapter is registered as `psgwatch`; `metadata.ods` is parsed with the standard library.

## Source
- University of Warsaw Dataverse, doi:10.58132/DCQYO1, https://danebadawcze.uw.edu.pl/dataset.xhtml?persistentId=doi:10.58132/DCQYO1 . Version 1 (published 2025-10-29), author Piotr Biegański, Faculty of Physics, University of Warsaw.
- Licence: CC BY 4.0 (file-level licence in the Dataverse API). Condition: attribution.
- Citation of the associated paper listed by the record: Biegański P., Duszyk-Bogorodzka A., Wołyńczyk-Gmaj D., Gmaj B., Durka P. (2026). Universal approach to actigraphic sleep/wake scoring, verified against 5 classic algorithms on 3 datasets. Scientific Reports, doi:10.1038/s41598-026-45568-0. Cite the dataset DOI as well.
- Content: 43 lab PSG recordings of 43 people, with GENEActiv Original on both wrists. Only 37 were staged by an expert (AASM). Recording IDs `PsgWatch-1..45` (no 37, 38).

## Downloaded / skipped
Downloaded and md5-verified: `actigraphy.zip` (unzipped to `actigraphy/`, 175 `.bin`), 37 `PsgWatch-N.obci.tag`, 43 `.obci.xml` (42 `PsgWatch-N` plus `PsgWatch-2-2.obci.xml`, a second PSG part of recording 2 that has no tag and is unused), `metadata.ods`. Skipped: the raw PSG `.obci.raw` (about 65 GB). Consequence: the PSG ECG is not used. It would not be a wearable signal anyway.

## Layout
- `actigraphy/PsgWatch-N_<left|right> wrist_<serial>_<extraction date time>.bin`: two GENEActiv devices per wrist (4 per night; 3 for PsgWatch-34 and PsgWatch-43). Recordings 12, 27 and 44 contain a second extraction of the same device. For 27 the two files are sample-for-sample identical.
- `PsgWatch-N.obci.tag`: OpenBCI/Svarog page tags, one `PAGE` tag per 20 s (`position` in seconds from PSG sample 0, `length` 20). The `<name>` inside every tag file says `PsgWatch-3.obci.raw` (copy artefact). The file name is the identity: tag lengths match each recording's `sampleCount` / 500 Hz.
- `PsgWatch-N.obci.xml`: signalML header: 500 Hz, 24 channels, `sampleCount`, `firstSampleTimestamp` (UTC epoch of PSG sample 0).
- `metadata.ods`: Recording, Tags, Age, Sex, Handedness (one row per person, parsed with the standard library, no odfpy).
- Every person has exactly one PSG night, so subject = recording (`PsgWatch-N`) and `record` = the same string.

## GENEActiv `.bin` format (verified on the files)
Text file. Header `Key:Value` lines, then per page: `Recorded Data`, key/value lines (`Page Time`, `Temperature`, `Measurement Frequency` 75 Hz, ...) and one line of 3600 hex characters = 300 samples x 48 bits. Bit layout (big-endian): x 12 bits, y 12, z 12 (two's complement), light 10, button 1, reserved 1. Acceleration in g = `(raw * 100 - offset) / gain` with the per-axis gain and offset of the header. The format agrees with the manufacturer manual and R `GENEAread`; no third-party parser is used. Check on real data: median |a| per used night 0.979 to 1.019 g (device range +-8 g; a few samples reach 8.1 g and are handled by `clip_to_range` after binning), pages exactly 4.000 s apart. Audit of all 147 files of the 37 tagged recordings: no malformed page, declared page count equals parsed pages, no time gaps.

## Channel to slot (E1)
| slot | source | note |
|---|---|---|
| activity | mean ENMO per 5-min bin, g | needs >= 50% of the 22500 samples of a bin (as sleepaccel) |
| movement_var | variance of the acceleration norm per bin, g^2 | same rule |
| tod_sin | sin(2 pi h / 24), h = local clock hour of the bin centre | local = UTC + header `Time Zone` (all headers agree with Europe/Warsaw incl. DST: +01:00 until 2024-03, +02:00 from 2024-04) |
| rhr, rmssd, sdnn | NaN | the GENEActiv has no PPG |
| skin_temp | NaN | see decisions |
| resp_proxy | NaN | not recorded |

Light and button are not used.

## Labels
Tag name to class: wake -> 0, s1 and s2 -> 1 (light), s3 -> 2 (deep), rem -> 3, `unin/art` and any page absent from the file -> unscored. Bin label = class with >= 9 of the 15 pages in the 5-min bin (the same 60% rule as the 30 s datasets via `sleepcommon.EPOCHS_PER_BIN_AGREE`), else unscored. A night is used when at least `MIN_NIGHT_H` = 4 h are scored.
Four tagged recordings (PsgWatch-17, 35, 36, 41) are excluded: 1.4 to 3.6 h scored, because 50 to 80% of the pages are `unin/art`. This leaves 33 nights.

## Time base and alignment
- PSG clock: `firstSampleTimestamp` (UTC epoch of sample 0) + tag position. Bins are 300 s from PSG sample 0.
- Watch clock: `Page Time` (local, ms resolution) minus the header time zone, per page; samples inside a page are `i / 75 Hz` later.
- Only absolute clocks are used; nothing is shifted by hand.
- Measured offset watch vs PSG (real data, 33 nights, one device each): for each night the correlation between per-20 s-page ENMO and the wake label was computed at watch shifts of -600 to +600 s in 20 s steps. Pooled over the nights the maximum is at 0 s (r = 0.22). Per night the maximum is at 0 s in 22 of 33 nights and within +-40 s in 24; the other nights have weak correlation (r < 0.2) and a flat curve, so the peak position is not informative. So there is no detectable systematic offset (resolution about 20 s). This is a statistical check; the PSG raw files were not available to compare events directly.
- Device clock drift is written by the operator in `Extract Notes` (for the chosen devices of the 33 nights -0.5 to +1.2 s; 1.8 s for one device that is not chosen). It is not corrected: the sign convention is not documented and 1.2 s is 0.4% of a bin. `psgwatch.clock_drift_s(subject)` returns it.
- Two devices on one wrist agree: lag 0 s (1 s resolution, r = 0.57 to 0.71 on the norm differences, 3 nights tested).
- Watch coverage of the scored bins is 100% (3015 of 3015 scored bins have activity).

## Decisions
1. **One wrist per night.** Non-dominant wrist from `metadata.ods` Handedness (R -> left, L -> right; unknown -> left). The 33 used nights: 29 left, 4 right (PsgWatch-16, 25, 32, 42; left-handed). The other wrist is not used, never averaged and never mixed in. It stays available in `actigraphy/` for a wrong-wrist robustness test; `wrist_files(subject, "right")` lists it.
2. **One device per wrist.** Among the two devices on the chosen wrist, the one whose header span (first page time + declared pages x 300 / 75 Hz) covers most of the scored PSG interval in whole bins; ties go to the lowest serial number. The device chosen per night is deterministic and is the first-pass choice only.
3. **skin_temp = NaN.** The GENEActiv temperature is the sensor inside the case (0.1 degC steps). On these nights the per-night median is 31.4 degC (range of medians 27.1 to 37.2 degC, 5th to 95th percentile of the night 29.5 to 34.8). It is warmed by the wrist and bedding and lags, so it is not skin temperature, and mixing it with Empatica or ring skin temperature would put a shifted distribution in a slot meant for skin. Page temperature is parsed (`GeneaFile.page_temp_c`) if a later device-temperature slot is added.
4. **rhr, rmssd, sdnn = NaN.** No PPG on the watch. The PSG ECG exists but its raw data were not downloaded and it would leak a non-wearable signal.
5. **Natural missingness.** 5 of the 8 E1 slots are always NaN (62.5%); activity, movement_var and tod_sin are observed in every scored bin. PSGWatch is therefore an accelerometer-only E1 set, a natural-missingness test for models trained with heart slots. Bins where the device recorded less than half a bin are NaN, never filled; the adapter returns no samples for a night when the device covers less than 50% of its scored bins (`MIN_WATCH_COVERAGE`; no night is excluded by it).
6. **Time zone from the header, not a tz database.** Each header names the UTC offset; the nights do not cross a DST change and the offsets equal Europe/Warsaw's for all 33 nights (checked with `zoneinfo`).
7. **No 30 s epochs.** Scoring is in 20 s pages, so `sleepcommon.bin_labels` (6 of 10) is not used. The adapter requires the page length to divide the 300 s bin.
8. **Dedup.** Identical duplicate extractions (recordings 12, 27, 44) never matter, since ties go to the lowest serial and then the file name.

## Quality and counts (measured)
- Tagged recordings: 37. Used nights: 33 (4 with < 4 h scored).
- Scored 5-min bins in the used nights: 3015. E1 windows (24-bin context, stride from `configs/tasks.json`): 2310 = wake 378, light 1399, deep 173, REM 360.
- Page-tag gaps: PsgWatch-3 has five and PsgWatch-45 one place where pages are missing from the tag file; those pages are unscored.
- Conventions: no values are imputed, forward-filled or zero-filled.
