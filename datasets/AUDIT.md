# Dataset audit

What each dataset really contains, checked on the downloaded files. Audited 2026-12-11 on the files in `data/`. NHANES lab files, HMC and the PhysioNet wearable-device stress dataset were added afterwards (about 85 GB in total for the core set). The 2026-12-12 additions and the confirmation sets are covered in the last sections. Facts come from file headers, label files and `datasets/audit_probe.py` (read-only, no features, no imputation). The downloader writes the per-dataset status (size, checksum result) to `data/STATUS.txt`; that file is local and git-ignored. Sources, access and download commands are in [`MANIFEST.md`](MANIFEST.md); per-dataset data cards for the added sets are in [`../docs/datasets/`](../docs/datasets/README.md).

No data are in this repository. `data/` and `artifacts/` are git-ignored; every reader downloads the data from the original sources and can check it with `mtmk check-data`.

**How the sections relate.** The "Per dataset" sections below record what each file set contains and which head it could fill when it was audited (2026-12-11). The tasks that were actually built, and the role each dataset plays, are in the next table and in `configs/tasks.json`. Where the two differ, the table is current. The audit-time statements stay as written because they document the data, not the task design.

## Benchmark usage

| Dataset | Tasks | Role |
|---|---|---|
| SleepAccel, HMC | E1, E1multi | modelled (5-fold subject CV) |
| Sleep-EDF Expanded | E1eeg | modelled on cassette nights; telemetry nights are the external shift test |
| WESAD, wearable-device stress | E2, E2multi | modelled |
| PPG-DaLiA | E2act | modelled (activity proxy, no stress label) |
| CAPTURE-24 | E2cap | modelled (diary labels) |
| NHANES 2011-12 and 2013-14, with `nhanes-labs` for the label | E3, E4 | modelled |
| PTB-XL | ECG12 | modelled (holdout protocol) |
| CinC 2017 | ECG1 | modelled |
| DREAMT, Wearanize+ | E1multi | modelled (training) |
| Stress-Predict | E2multi | modelled (training) |
| LifeSnaps | E4fit | modelled |
| PSGWatch, BIDSleep | E1multi | external shift tests |
| Georgia, Chapman-Shaoxing and Ningbo, UCDDB | CCD v2 | untouched confirmation sets (simulated faults) |
| Noise Holter, CinC 2011 set A | CCD v2 real faults | untouched confirmation sets (graded real faults) |
| MIT-BIH Arrhythmia, BIDMC | `mtmk reliability` | signal-pipeline validation |
| MIT-BIH Polysomnographic | none | downloaded, not an endpoint |

The v2 dual-track benchmark reuses these tasks and adds no dataset.

## Blocking findings

1. **E3 drift label (resolved).** The first download had no outcome file. `data/nhanes-labs` now holds `GHB`, `GLU`, `BMX`, `BPX` for both cycles (8 files, 8.1 MB). E3 uses HbA1c group, see D11. Adults with PAXHR and HbA1c: 4,706 (2011-12) and 4,965 (2013-14). HbA1c at or above 6.5: 525 and 529; 5.7 to 6.5: 1,325 and 1,279. Fasting glucose overlaps with PAXHR for only 2,725 and 2,771 participants.
2. **Manifest differs from the real contents** (none stops a download, all affect the paper text; `MANIFEST.md` now carries the corrected values):
   - PTB-XL has 21,799 records and 18,869 patients, not 21,837.
   - SleepAccel is 2.2 GB on disk, not 0.56 GB (includes 125 files across heart_rate, motion, steps, labels). Its own `LICENSE.txt` is ODC-By 1.0, not "none stated".
   - WESAD is 17 GB unpacked (2.25 GB zip). PPG-DaLiA is 23 GB unpacked (each subject stores the signals twice, as `.pkl` and `.h5`).
   - NHANES has hourly summaries only. There is no 80 Hz raw data and no minute file.
   - CAPTURE-24 is 6.9 GB; licence confirmed as CC BY 4.0 on the ORA record.
3. **Unit mismatch for the `activity` slot (g), resolved in the schema.** WESAD E4 counts are converted with `g = counts / 64` (verified: median magnitude 63 counts). PPG-DaLiA `.pkl` wrist ACC is already in g (verified: median 1.0), so it is not converted. NHANES MIMS stays its own unit group with per-group standardisation. See DESIGN section 1 and D12.

The downloads listed below passed their recorded integrity checks. Refer to [publication restrictions](#publication-restrictions) for usage terms.

## Verification summary

| Dataset | Files | Size | Checksum |
|---|---|---|---|
| nhanes | 6 | 269 MB | none published; local `SHA256LOCAL.txt` written |
| nhanes-labs | 8 | 8.1 MB | none published; local `SHA256LOCAL.txt` written |
| mitdb | 705 | 107 MB | PASS 704/704 (SHA256SUMS.txt) |
| bidmc | 484 | 209 MB | PASS 483/483 |
| cinc2017 | 83 | 1.4 GB | none published; `unzip -t` OK |
| sleepaccel | 126 | 2.2 GB | PASS 125/125 (bundled SHA256SUMS.txt, checked after download) |
| wesad | 76 | 17 GB | none published; archive SHA-256 in STATUS.txt |
| ppg-dalia | 76 | 23 GB | none published; archive SHA-256 in STATUS.txt |
| sleep-edfx | 399 | 8.2 GB | PASS 398/398 |
| ptb-xl | 87,204 | 3.2 GB | PASS 87,203/87,203 |
| capture24 | 153 | 6.9 GB | none published; archive SHA-256 in STATUS.txt |
| hmc | 458 | 16 GB | PASS 457/457 |
| wearable-stress | 709 | 250 MB | PASS 708/708 |

"Unverified" means no publisher checksum exists. Those archives passed `unzip -t`, and the files were not altered after extraction.

## Per dataset

Head key: E1 sleep `[120,8]`, E2 state/trend `[24,7]`, E3 drift `[30,1]`, E4 personal trend `[168,6]`. Nominal slots: c0 rmssd, c1 sdnn, c2 rhr, c3 skin_temp, c4 spo2, c5 activity, c6 circadian, c7 sleep_duration.

### SleepAccel
- Present: 31 subjects. Per subject: `heart_rate`, `motion`, `steps`, `labels`.
- Channels: Apple Watch heart rate (bpm, irregular timestamps, about 1 per 5 s), 3-axis acceleration (g, about 50 Hz; e.g. 982,000 lines for one subject), steps.
- Time axis is seconds relative to the PSG start (recording begins days before it for some subjects). No wall-clock time.
- Labels: 30 s PSG epochs, 27,211 total. 0 wake 2,429; 1 N1 1,821; 2 N2 12,954; 3 N3 3,329; 4 N4 356; 5 REM 5,884; -1 unscored 438.
- Benchmark use: tasks **E1** and **E1multi**.
- Audit-time head fit: **E1** (the only wearable-to-PSG set). Fills rhr, activity, movement_var.
- Missing: rmssd, sdnn (no RR, HR only), skin_temp, spo2, resp_proxy, and tod_sin/circadian (no clock time).
- Licence: ODC-By 1.0 (attribution).

### Sleep-EDF Expanded
- Present: 153 cassette nights (78 subjects), 44 telemetry nights (22 subjects). Total 197 nights, 100 subjects. PSG `.edf` plus Hypnogram `.edf` for each.
- Cassette channels: EEG Fpz-Cz and Pz-Oz (uV, 100 Hz), EOG horizontal (uV, 100 Hz), oro-nasal respiration (1 Hz), submental EMG (uV, 1 Hz), rectal temperature (degC, 1 Hz), event marker.
- Telemetry channels: EEG Fpz-Cz, Pz-Oz, EOG, EMG (all 100 Hz), marker. No respiration, no temperature.
- Labels (R&K, 30 s): W 4,461; 1 7,292; 2 8,171; 3 4,820; 4 1,462; R 1,953; "?" 174 (unscored/movement). Counts are annotation entries, not epochs.
- Benchmark use: task **E1eeg** (EEG band powers, EMG and respiration), cassette nights modelled, telemetry nights external.
- Audit-time head fit: **E1, EEG-only variant** only. No HR, HRV, SpO2 or wrist motion exist, so almost all eight slots are NaN. Respiration (cassette only) could feed resp_proxy. Rectal temperature must not be placed in skin_temp.
- Licence: ODC-By 1.0.

### WESAD
- Present: 15 subjects (S2 to S17, no S1 or S12). Each has `.pkl`, `_E4_Data.zip`, `_respiban.txt`, `_quest.csv`, `_readme.txt`.
- Wrist (Empatica E4): BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz (degC), ACC 32 Hz. E4 zip also has `IBI.csv`, `HR.csv`. Chest (RespiBAN, 700 Hz): ECG, EDA, EMG, Temp, Resp, ACC.
- Labels per sample at 700 Hz: 0 transient, 1 baseline, 2 stress, 3 amusement, 4 meditation, 5 to 7 ignore. S2 counts: 1,589,000 / 826,000 / 507,500 / 260,400 / 557,200.
- Benchmark use: tasks **E2** and **E2multi**.
- Audit-time head fit: **E2** (stress vs non-stress: baseline and amusement against TSST). Fills rmssd and rhr (from E4 IBI), skin_temp, activity. Wrist ACC is raw E4 counts (1/64 g).
- Alignment: the pickle's wrist streams are a crop that starts 21 to 26 minutes into the E4 session; `IBI.csv` is timed from the session start. The adapter finds the crop by matching BVP samples exactly and shifts the IBI times.
- Missing: spo2, sleep_duration, circadian (single short lab session, clock time present but not a daily rhythm).
- Licence: the [WESAD provider](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) specifies scientific, non-commercial use with attribution.

### PPG-DaLiA
- Present: 15 subjects (S1 to S15). Each has `.pkl`, `.h5`, `_E4.zip`, `_activity.csv`, `_quest.csv`.
- Channels: wrist BVP 64 Hz, EDA 4, TEMP 4, ACC 32; chest ECG, EDA, EMG, Temp, Resp, ACC at 700 Hz.
- Labels: activity id 0 to 8 (4 Hz, 36,848 samples for S1) with named segments in `_activity.csv`; reference heart rate per 8 s window, 2 s shift (4,603 windows for S1); R-peaks.
- Benchmark use: task **E2act** (dynamic vs static activity).
- Audit-time head fit: **E2** (activity-class proxy). No stress label exists. Same filled and missing slots as WESAD.
- Licence: the [PPG-DaLiA provider](https://kristofvl.github.io/usi/data_ppgdalia.html) specifies scientific, non-commercial use with attribution.

### NHANES 2011-12 (G) and 2013-14 (H)
- Present: `DEMO_G` 9,756 and `DEMO_H` 10,175 participants; `PAXHD` 7,821 and 8,913; `PAXHR_G` 1.31 M hourly rows for 6,917 participants; `PAXHR_H` 1.48 M rows for 7,776. Median 193 hourly rows per participant (about 8 days).
- Channels in `PAXHR`: hourly summaries, e.g. `PAXMTSH` (MIMS), `PAXAISMH`, `PAXVMH`, `PAXTMH`, wear and sleep-wake minute counts (`PAXWWMH`, `PAXSWMH`, `PAXNWMH`), `PAXQFH` quality flag. Meanings are confirmed from the CDC codebook (saved in `docs/codebooks/PAXHR_G.txt` and `PAXHR_H.txt`): `PAXMTSH` is the hour **sum** of per-minute MIMS triaxial values over valid minutes; `PAXVMH` is the valid minute count; `PAXWWMH`, `PAXSWMH`, `PAXNWMH` and `PAXUMH` are valid wake-wear, sleep-wear, non-wear and unknown minutes assigned by the CDC algorithm, and they add up to `PAXVMH`; `PAXLXSH` is the hour sum of ambient light (lux, capped at 2,500 per minute mean); `PAXQFH` counts quality flags. Because `PAXMTSH` is a sum, it scales with the number of valid minutes. An adapter must divide by `PAXVMH` (a rate, not imputation) and set hours with `PAXVMH` = 0 to NaN.
- Labels: demographics (age 0 to 80, sex, ethnicity) in the main files. Outcome labels are in `data/nhanes-labs`: HbA1c `LBXGH` (6,145 and 6,643 non-null), fasting glucose `LBXGLU` (3,033 and 3,172), BMI/body measures, blood pressure. Sleep-wake minutes are algorithm output, not PSG.
- Benchmark use: tasks **E3** and **E4**.
- Audit-time head fit: **E3 weak** (HbA1c group label, activity input only). **E4 weak** (hourly activity only, 168 steps fit one week). Missing: rmssd, sdnn, rhr, skin_temp, spo2, circadian. Sleep duration could only be an algorithmic proxy.
- Licence: public domain (CDC/NCHS).

### CAPTURE-24
- Present: 151 participants (99 F, 52 M; age bands 18-29: 43, 30-37: 37, 38-52: 37, 53+: 34), one `P###.csv.gz` each, plus `metadata.csv` and `annotation-label-dictionary.csv`.
- Channels: wrist accelerometer x, y, z at 100 Hz (g), Axivity AX3. P001 has 10,020,001 rows (about 28 h).
- Labels: free-text annotation (206 strings) mapped to 10-class Willetts (sleep, sitting, standing, walking, household-chores, manual-work, bicycling, sports, vehicle, mixed) and 4-class Walmsley (sleep, sedentary, light, moderate-vigorous). Sleep comes from a diary, not PSG.
- Benchmark use: task **E2cap** (`[24,7]` windows, diary-based four-class behaviour label). It is not used for E4.
- Audit-time head fit: **E4 partial** (about 24 h per person, so not 168 steps). Fills activity only. All other slots NaN. Not usable for E1.
- Licence: CC BY 4.0 (ORA record).

### HMC sleep staging 1.1
- Present: 151 PSG recordings (`SN001`-`SN154`, three numbers unused), each with `_sleepscoring.edf` and `.txt`. 85 M / 66 F, mean age 53.9.
- Channels: EEG F4-M1, C4-M1, O2-M1, C3-M2, EMG chin, EOG E1-M2, E2-M2, ECG, all 256 Hz, uV.
- Labels: AASM 30 s epochs (W, N1, N2, N3, R), lights off and on markers.
- Clock: recordings start between 22:46 and 00:46; dates are anonymised (2001-01-01), times are not.
- Benchmark use: tasks **E1** and **E1multi**.
- Audit-time head fit: **E1** through ECG-derived rhr, rmssd, sdnn and resp_proxy, plus tod_sin. No wrist motion or skin temperature. Clinical population: several nights have long arrhythmic stretches; HRV is NaN there (D20).
- Licence: CC BY 4.0.

### PhysioNet wearable-device dataset (stress sessions)
- Present: 36 subjects in `Wearable_Dataset/STRESS` (S01-S18 protocol V1, f01-f18 protocol V2; f14 split into `f14_a` and `f14_b`). Empatica E4: BVP 64 Hz, ACC 32 Hz (1/64 g), EDA and TEMP 4 Hz, IBI, tags.
- Labels: protocol segments from `tags.csv` (see `src/mtmk/adapters/wearable_stress.py`); most stress tasks last 30 s, so only the longer segments (baseline, rests, Stroop, TMCT) produce 5-min-bin windows: 502 non-stress and 38 stress windows from 35 subjects.
- Known defects (`data_constraints.txt`): S02 duplicated export (truncated), f07 PPG and temperature invalid (set to NaN), f14 split without usable tags (excluded).
- Benchmark use: tasks **E2** and **E2multi**.
- Audit-time head fit: **E2**. Same channels as WESAD.
- Licence: ODC-By 1.0.

### PTB-XL 1.0.3
- Present: 21,799 records, 18,869 patients, 12 leads at 100 Hz (`records100`) and 500 Hz (`records500`), 10 s each. `strat_fold` 1 to 10.
- Labels: 71 SCP diagnostic codes (top: SR 16,748; NORM 9,514). Demographics: age, sex, height, weight.
- Benchmark use: task **ECG12** (normal vs abnormal 12-lead ECG, lead-dropout scenarios).
- Audit-time head fit: none of the four sleep, state and trend heads. No HRV channel is stored; it would be derived.
- Licence: CC BY 4.0.

### BIDMC
- Present: 53 records of 8 min (60,001 samples at 125 Hz): RESP, PLETH, V, AVR, II. Numerics (`*n`): HR, PULSE, RESP, SpO2 at 1 Hz (481 s). Breath annotations.
- Benchmark use: signal validation only (`mtmk reliability`: HR from PPG against ECG). No task. ICU patients (hospital domain).
- Licence: ODC-By 1.0 with a PhysioNet note that files are modified copies.

### CinC 2017
- Present: 8,528 recordings inside `training2017.zip` (8,528 `.hea` plus `.mat`), single lead, 300 Hz, 9,000 samples shown for A00001 (ADC units, 1000 per mV). Participant entries (`sources/`) and `REFERENCE-v0` to `v3`. The zip is kept nested; unpack on use.
- Labels (REFERENCE-v3): N 5,076; A 758; O 2,415; ~ 279 (noisy).
- Benchmark use: task **ECG1** (normal, AF, other, noisy).
- Audit-time head fit: none of the four sleep, state and trend heads. Single-lead rhythm and quality reference.
- Licence: dataset ODC-By 1.0; contributor sources under CC BY 3.0.

### MIT-BIH Arrhythmia
- Present: 48 records (47 patients), 2 leads, 360 Hz, 30 min (650,000 samples), beat annotations (`.atr`).
- Benchmark use: signal validation only (`mtmk reliability`: R-peak detection). No task.
- Licence: ODC-By 1.0 (PhysioNet page; no licence file in the folder).

## Head coverage summary (audit-time, 2026-12-11)

This table answers which datasets could fill each head when the data were audited. The built tasks differ in places: PPG-DaLiA is E2act, CAPTURE-24 is E2cap and not E4, and E4 uses NHANES only (see Benchmark usage above).

| Head | Label present | Datasets that can fill it | Main gaps |
|---|---|---|---|
| E1 sleep | yes (PSG) | SleepAccel (wearable), HMC (ECG), Sleep-EDF (EEG variant) | SleepAccel: no HRV, no clock; HMC: no motion; neither has skin_temp or spo2 |
| E2 state/trend | proxy only (stress, activity, behaviour) | WESAD, wearable-stress, PPG-DaLiA, CAPTURE-24 | no spo2 or sleep_duration anywhere; circadian only in CAPTURE-24 |
| E3 drift | yes (HbA1c group, NHANES labs) | NHANES | activity only; weak 7-to-30 padding |
| E4 personal trend | self-supervised, no external label needed | NHANES hourly, CAPTURE-24 (partial) | activity channel only, units differ |

## Publication restrictions

The benchmark reports aggregate research results. Access, attribution, and redistribution terms vary by dataset.

- ODC-By 1.0 (attribution): SleepAccel, Sleep-EDF, BIDMC, CinC 2017, MIT-BIH, wearable-device stress dataset.
- CC BY 4.0: PTB-XL, CAPTURE-24, HMC.
- Public domain: NHANES.
- WESAD and PPG-DaLiA providers specify scientific, non-commercial use with attribution. See the [WESAD source terms](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) and [PPG-DaLiA source terms](https://kristofvl.github.io/usi/data_ppgdalia.html).
- Do not commit raw data. `data/` and `artifacts/` (processed windows, predictions, trained and exported models) are git-ignored, so only code, configs, docs and `results/*.json` aggregates are in the repository.
- PhysioNet citation requirements apply to every PhysioNet set.
- The additions of 2026-12-12 and the confirmation sets have their own licences, listed in the last section. DREAMT requires signed access (D28, D34).

## Additions, 2026-12-12

Downloaded by `datasets/download_core.sh` (PhysioNet sets queued by `datasets/physionet_queue.sh`) and `datasets/wearanize_extract.py`. One data card per dataset is in `docs/datasets/`: source, licence, what was fetched or skipped, channel and label mapping, and coverage measured on the real files. Decisions D25 to D33 explain the choices.

| Dataset | Role | Fetched | Checksum |
|---|---|---|---|
| dreamt (2.2.0) | E1multi train | `data_64Hz/` (100 nights), participant_info.csv, Metadata.txt; `data_100Hz/` skipped | PASS 103/103 (PhysioNet SHA256SUMS.txt) |
| wearanize (Wearanize+ OA PlugNPlay Parquet v1.1) | E1multi train | 100 nights reduced to E4, ActivPAL and score tracks (0.5 GB) | PASS 100/100 source parquet against publisher MANIFEST.txt before reduction |
| psgwatch (Dataverse doi:10.58132/DCQYO1) | E1multi external | actigraphy.zip (unzipped), stage tags, headers, metadata.ods; 65 GB raw PSG skipped | PASS 82/82 (Dataverse md5) |
| bidsleep (1.0.1) | E1multi external | all 253 nights (project zip, 28 GB unpacked) | PASS 761/761 (bundled SHA256SUMS.txt) |
| stress-predict (GitHub commit f49d2ea) | E2multi train | full repository | git commit pinned, no published sum |
| lifesnaps (Zenodo 7229547) | E4fit train | rais_anonymized.zip unpacked (9.1 GB) | PASS (Zenodo md5) |
| noise-holter (1.0.0) | CCD v2 real-fault confirmation, ECG1 | full project | PASS 24,524/24,524 |
| cinc2011 (Challenge 2011 1.0.0) | CCD v2 real-fault confirmation, ECG12 | project zip plus set-a and set-b tarballs (set B never read) | none published; local SHA-256 of both tarballs in SHA256LOCAL.txt |

The Nurse stress dataset (Dryad) was dropped by the owner's decision (D33), not for a technical reason.

Licences of the additions:
- PhysioNet Restricted Health Data License 1.5.0 (credentialed, no redistribution): DREAMT. See D28. Access needs a PhysioNet credentialed account and a signed data-use agreement; see [`MANIFEST.md`](MANIFEST.md).
- CC BY 4.0: Wearanize+ OA, LifeSnaps, PSGWatch.
- ODC-By 1.0: Noise Holter Database.
- MIT: Stress-Predict.
- ODC-By 1.0: BIDSleep (LICENSE.txt), CinC 2011 (project page, read 2026-12-13).

## Confirmation sets for CCD v2 (downloaded 2026-12-12)

Downloaded by the core run of `datasets/download_core.sh`. They are untouched confirmation sets, never used for training or model selection (D23). Checksums and sizes are from `data/STATUS.txt`; record counts and licences are from `MANIFEST.md` and `configs/datasets.json`.

| Dataset | Role | Files | Size | Checksum | Records | Licence |
|---|---|---|---|---|---|---|
| ucddb | secondary confirmation, E1 | 103 | 1.3 GB | PASS 102/102 | 25 | ODC-By 1.0 |
| slpdb (MIT-BIH Polysomnographic) | downloaded, not an endpoint | 115 | 633 MB | PASS 114/114 | 18 | ODC-By 1.0 |
| georgia (Challenge 2021 slice) | primary confirmation, ECG12 | 20,701 | 1.3 GB | PASS 20,699/20,699 | 10,344 | CC BY 4.0 |
| ecg-arrhythmia (Chapman-Shaoxing and Ningbo) | primary confirmation, ECG12 | 90,760 | 5.4 GB | PASS 90,759/90,759 | 45,152 | CC BY 4.0 |

The earlier audit of the core set did not cover these four; the file counts above are the downloader's counts, and the record counts are the publishers' counts as listed in the manifest.
