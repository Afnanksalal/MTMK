# More open data for MTMK: ECG/PPG, stress, wrist activity and sleep

> Update 2026-12-13: this is the survey as written. The Nurse stress set it lists was dropped by the owner ([D33](../DECISIONS.md)); the other sets are tracked in [`DATA_PLAN.md`](DATA_PLAN.md). Access, licence and size facts are as checked on 2026-12-12 and were not re-checked later.

Searched 2026-12-12. No data downloaded, no code changed. Constraint: public download with no data-use agreement (DUA) and no credentialing. Gated sets are listed separately at the end.

## How "verified" is defined

- **VERIFIED**: I fetched the project page or the host's metadata API and read the licence, access mode, size, subjects, devices and labels from it. For PhysioNet I also confirmed the file index answers HTTP 200 without login.
- **Zenodo caveat**: Zenodo blocked the machine used for this survey (HTTP 403 on its web and API). Zenodo records are VERIFIED through DataCite metadata and Zenodo's OAI-PMH feed (licence, access right, description). File sizes for Zenodo records are therefore not checked.
- **UNVERIFIED** marks a fact I could not read from the host (stated per row).
- PhysioNet's catalogue (all 580 current projects) was filtered by keyword, then each shortlisted page was read. DataCite was used to search Zenodo, Figshare, Dryad, OSF, Mendeley, IEEE DataPort, Dataverse and UCI.

## Contract fit rules used below

- ECG12 `[1000,12]` at 100 Hz: any 12-lead ECG of 10 s or more, resampled. ECG1 `[900,1]` at 100 Hz: any single lead, resampled.
- E2 and E2act use 5-minute bins with `context_bins: 3` (15 min). Stress sets need class segments of 15 min or more to yield windows; the existing wearable-stress set already gave only 38 stress windows. E2cap and E1 use 24 bins (2 h).
- E2 slots are rmssd, rhr, skin_temp, spo2, activity, circadian, sleep_duration. Empatica E4 files (IBI, HR, TEMP, ACC) fill four slots as in WESAD. Sets with real clock time can fill `circadian`, which no E2 set does now.

## Ranking by value

| # | Dataset | Strengthens | Why |
|---|---|---|---|
| 1 | CODE-15% | ECG12 | 345,779 exams, 233,770 patients, a third site and country |
| 2 | BIDSleep (Apple Watch + Dreem) | E1 | 47 subjects, 253 nights, same device family as SleepAccel, has clock time |
| 3 | Nurse stress (Dryad) | E2 | Only real-workplace E4 set, 1,250 h, CC0 |
| 4 | Long-term ECG + wrist PPG with AF (Lithuania) | ECG1 | Patch ECG and wrist PPG, 39 patients, 5 to 8 days each |
| 5 | Stress-Predict | E2 | E4 with IBI, TEMP, ACC, 35 subjects, task labels |
| 6 | SHDB-AF, IRIDIA-AF, LTAFDB, AFDB | ECG1 | Four Holter AF sets from Japan, Belgium, US |
| 7 | Noise Holter DB, BUT QDB | ECG1, CCD v2 fault study | Real ambulatory noise labels |
| 8 | Newcastle PSG + GENEActiv, PSGWatch | E2cap, E1 | PSG sleep labels on wrist accelerometers |
| 9 | CPSC 2018 + INCART (inside CinC 2021), MIMIC-IV-ECG | ECG12 | More sites; second is large but weakly labelled |
| 10 | GalaxyPPG, CogWear | E2 | Consumer watch plus E4, TSST-style stress |

## Group 1: wearable and ambulatory ECG/PPG

| Dataset (URL) | Licence, access, size | Subjects, devices, signals | Labels | Fit | Status |
|---|---|---|---|---|---|
| [CODE-15%](https://doi.org/10.5281/zenodo.4916206) | CC BY 4.0, open, size not checked | 345,779 exams, 233,770 patients, Brazil telehealth network; HDF5 `(N,4096,12)` | 1dAVb, RBBB, LBBB, SB, ST, AF flags; `normal_ecg` from an automatic system; mortality | ECG12 direct (labels are automatic, noisier than PTB-XL) | VERIFIED (DataCite) |
| [SHDB-AF](https://physionet.org/content/shdb-af/1.0.1/) | ODC-By, open, 8.3 GB | 122 patients, 128 Holter recordings, Fukuda 125 Hz, 2 leads, about 24 h | Beat-level rhythm marks (AFIB, AFL, AT, PAT, NOD, N) by a cardiology fellow; 98 recordings annotated | ECG1 adapter: cut 10 s segments, map to normal/AF/other | VERIFIED |
| [IRIDIA-AF](https://doi.org/10.5281/zenodo.8186846) | CC BY 4.0, open | 152 patients, 167 Holter records of 19 to 95 h, Belgium, 200 Hz | AF episodes reviewed by a cardiologist and a nurse | ECG1 adapter | VERIFIED (DataCite) |
| [LTAFDB](https://physionet.org/content/ltafdb/1.0.0/) | ODC-By, open, 3.7 GB | 84 recordings of 24 to 25 h, 2 leads, 128 Hz | Manually reviewed rhythm and beat labels | ECG1 adapter | VERIFIED |
| [MIT-BIH AFDB](https://physionet.org/content/afdb/1.0.0/) | ODC-By, open, 635 MB | 25 recordings of 10 h, 2 leads, 250 Hz | AFIB, AFL, J, N rhythm marks | ECG1 adapter | VERIFIED |
| [CPSC 2021](https://physionet.org/content/cpsc2021/1.0.0/) | CC BY 4.0, open, 1.3 GB | 1,436 training records, 12-lead Holter or 3-lead wearable, lead I and II, 200 Hz | AF episode onsets and ends (at least 5 beats) | ECG1 adapter; test set is withheld | VERIFIED |
| [Icentia11k](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) | CC BY-NC-SA 4.0, open, 1.1 TB (subset downloadable by file) | 11,000 patients, chest patch (CardioSTAT), 250 Hz, up to 2 weeks | Beat type and rhythm (normal, AF, flutter) by 20 technologists | ECG1, best patch data; huge | VERIFIED |
| [Long-term ECG + wrist PPG, AF](https://doi.org/10.5281/zenodo.5815073) | "Other, non-commercial", open | 39 patients, 5 to 8 days (261 days total). ECG: Bittium Faros 180 patch, 500 Hz. Wrist PPG 100 Hz green LED, accelerometers 50 and 25 Hz | AF episodes, auto-detected then corrected by specialists; ECG-PPG time-aligned | ECG1 (patch ECG) and a future PPG-AF task. Read the exact licence text first | VERIFIED (DataCite); size not checked |
| [Noise Holter DB](https://physionet.org/content/noise-holter-database/1.0.0/) | ODC-By, open, 97 MB | 258 patients, 2 leads, 200 or 256 Hz, SpiderView/Flash/SAS and DMS myPatch devices, about 35 h | 6,255 segments: Clean 43.7%, N1 (QRS visible) 36.0%, N2 (QRS lost) 20.3%; kappa 0.83 | ECG1 "noisy" class; ground truth for the CCD v2 fault detector | VERIFIED |
| [BUT QDB](https://physionet.org/content/butqdb/1.0.0/) | CC BY 4.0, open, 4.5 GB | 15 subjects, 18 recordings of 24 h or more, Bittium Faros 180, ECG 1,000 Hz and 3-axis accelerometer 100 Hz, free living | Quality classes 1 to 3 by three annotators plus consensus | ECG1 noise class, motion-linked | VERIFIED |
| [BUT PPG](https://physionet.org/content/butppg/2.0.0/) | CC BY 4.0, open, 213 MB | 50 subjects, 3,888 recordings of 10 s, phone PPG 30 Hz, reference ECG, ACC; at rest and moving | Binary PPG quality and reference HR; single BP, SpO2, glucose values | PPG quality; no current PPG task | VERIFIED |
| [CinC 2021 training data](https://physionet.org/content/challenge-2021/1.0.3/) | CC BY 4.0, open, 13.6 GB | Adds CPSC 2018 (10,330 ECGs, 500 Hz, 6 to 144 s) and INCART (74 ECGs from 32 Holters, 257 Hz, 30 min); PTB-XL, Georgia, Chapman, Ningbo are already used | SNOMED diagnosis codes | ECG12 adapter for CPSC and INCART | VERIFIED |
| [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/1.0/) | ODC-ODbL, open, 97 GB | About 800,000 10 s 12-lead ECGs, 500 Hz, 160,000 patients | Machine-generated report text (`machine_measurements.csv`); cardiologist links and ICD labels need credentialing | ECG12 only with weak labels from parsing the machine text (mapping untested) | VERIFIED |
| [WildPPG](https://github.com/eth-siplab/WildPPG) | CC BY-NC-SA 4.0 per repo `LICENSE.md` (Hugging Face card says MIT, conflict), open, `WildPPG.mat` | 16 people, 13.5 h each, 216 h. Forehead, sternum, wrist, ankle: 3-channel PPG, ACC, temperature, altitude; Lead I ECG | HR from ECG (Pan-Tompkins plus cleaning); no rhythm or state labels | Signal validation of PPG HR in motion; no task | VERIFIED |
| [GalaxyPPG](https://doi.org/10.5281/zenodo.14635823) | CC BY 4.0, open | 24 people. Galaxy Watch 5 PPG, E4 (BVP 64, ACC 32, HR 1, TEMP 4 Hz), Polar H10 ECG | Protocol segments: baseline, reading, SSST and TSST stress, meditation, activities | E2 (E4 slots, short segments); E2act | VERIFIED (paper and DataCite) |
| [MIMIC PERform AF](https://doi.org/10.5281/zenodo.6807402) | ODbL, open | 35 ICU patients (19 AF, 16 non-AF), ECG and PPG | Record-level AF or non-AF | Small, ICU not ambulatory; low | VERIFIED (DataCite) |
| VitalDB ([waveforms](https://physionet.org/content/vitaldb/1.0.0/), [arrhythmia labels](https://physionet.org/content/vitaldb-arrhythmia/1.0.0/)) | CC BY 4.0, open, 102 GB and 22 MB | 6,388 surgical cases; 482 with annotated rhythm (10 rhythm classes) | Two-anaesthesiologist validated | Intra-operative, not wearable; low | VERIFIED |
| [Multi-site PPG](https://arxiv.org/abs/2605.17859) (earring, ring, watch, necklace; 350 h) | Download link not found | Polar H10 reference ECG | HR | Signal validation only | UNVERIFIED (paper only) |
| [PulseDB](https://github.com/pulselabteam/PulseDB), [IEEEPPG/TROIKA windows](https://doi.org/10.5281/zenodo.3902710), [PhysioNet wrist PPG](https://physionet.org/content/wrist/1.0.0/) | CC BY 4.0 / ODC-By, open | BP-labelled MIMIC/VitalDB clips; 3,096 wrist PPG windows with ACC and ECG HR; exercise wrist PPG, 52 MB | BP or HR only | No rhythm labels; signal validation only | VERIFIED |

Not useful for the tasks: the [smartwatch ECG simulator set](https://physionet.org/content/ecg-capable-smartwatches/1.0.1/) (CC BY-NC-SA, patient simulator signals, no real rhythms), the [SensSmartTech](https://physionet.org/content/senssmarttech/1.0.0/) 32-volunteer cardio set, and [tOLIet](https://physionet.org/content/tollet/1.0.1/) toilet-seat ECG. No openly downloadable Pulsewatch (smartwatch PPG, AF) data or Apple/KardiaMobile-derived AF set was found.

## Group 2: stress and affect with wrist devices

| Dataset (URL) | Licence, access, size | Subjects, devices | Labels | Fit | Status |
|---|---|---|---|---|---|
| [Nurse stress](https://doi.org/10.5061/dryad.5hqbzkh6f) | CC0, public on Dryad, 1.16 GB. Browser download; the API needs a free token. The abstract text still says "upon request", but the Dryad record is public | 15 nurses, about 1 week each, 1,250 h, Apr-May and Nov-Dec 2020, E4 | Stress events detected from the signals, validated by daily surveys (proxy). Signals listed: EDA, HR, skin temp, ACC; IBI/BVP not listed | E2: fills rhr, skin_temp, activity and real `circadian`; no rmssd unless IBI exists (UNVERIFIED) | VERIFIED |
| [Stress-Predict](https://github.com/italha-d/Stress-Predict-Dataset) | MIT licence on repo, open, data in the repo | 35 volunteers, 60 min, E4 raw (BVP, IBI, HR, EDA, TEMP, ACC) plus `tags` and time logs | Stroop, interview, hyperventilation = stress (1); breaks = baseline (0); PSS and STAI scores | E2 direct (same file layout as WESAD E4) | VERIFIED |
| [Wearable Exam Stress ("WESD")](https://physionet.org/content/wearable-exam-stress/1.0.0/) | ODC-By, open, 86 MB | E4 during 3 exams (1.5 to 3 h each); subject count not read from page | Only exam grades. No stress-vs-rest label | Poor for E2 (no stress-vs-rest label) | VERIFIED |
| [CogWear](https://physionet.org/content/consumer-grade-wearables/1.0.0/) | ODbL, open, 2.9 GB | 24 volunteers (11 pilot, 13 survey), E4 (BVP 64, EDA 4, TEMP 4 Hz), Galaxy Watch 4 PPG, Muse S EEG | Stroop vs baseline (task protocol) | E2 only for BVP and TEMP; short tasks | VERIFIED |
| [Neuro-stress resilience HCI](https://physionet.org/content/neuro-stress-resilience-hci/1.0.0/) | ODbL, open, 20 GB | 35 participants, E4 PPG/EDA/TEMP/ACC plus EEG and fNIRS | Six phases: baseline, work, Stress 1, Recovery 1, Stress 2, Recovery 2 | E2, phases likely 15 min or more (length UNVERIFIED) | VERIFIED |
| [En-Gage classroom](https://physionet.org/content/in-gauge-and-en-gage/1.0.0/) | ODC-By, open, 13.8 GB | 23 students, 6 teachers, 4 weeks, E4, 1,415 h of wearable data | Daily self-report of emotion and engagement (weak) | E2 trend only; has clock time | VERIFIED |
| [Non-EEG neuro status](https://physionet.org/content/noneeg/1.0.0/) | ODC-By, open, 4 MB | 20 healthy subjects, wrist biosensor: EDA, temp, ACC, HR, SpO2 (device and rates not read) | 7 stages: relaxation, physical, mini-emotional, cognitive stress | E2 with SpO2 filled; stages are minutes long | VERIFIED |
| [CATSA](https://doi.org/10.6084/m9.figshare.28690988) (and [2.0, 57 subjects, E4 + Shimmer](https://doi.org/10.21227/r3gc-wy16)) | CC BY 4.0; v1 on Figshare (6.8 MB zip) and Mendeley; 2.0 on IEEE DataPort needs an account (page says "Standard Dataset") | 50 subjects, E4 BVP, EDA, ACC, TEMP, HR | Baseline vs Stroop, Logic, Sudoku (and N-back in the Mendeley version) | E2 but segments are a few minutes: few 15 min windows | VERIFIED (v1) |
| [AffectiveROAD](https://www.media.mit.edu/tools/affectiveroad/) | No licence stated, direct zip, 48.7 MB (HTTP 200) | Real driving; E4 and chest strap | Continuous stress metric (details from the paper, not read here) | E2 candidate | Download VERIFIED, contents UNVERIFIED |
| [MAUS](https://doi.org/10.21227/q4td-yd35) | CC BY 4.0, IEEE DataPort open access (free account needed) | 22 people, 35 min: ECG, fingertip and wrist PPG, GSR | N-back workload level | Workload proxy; E2 via wrist PPG only | VERIFIED |
| [EmoWear](https://doi.org/10.5281/zenodo.10407278) | CC BY 4.0, open | 49 participants, E4 (BVP, EDA, TEMP, IBI, ACC) and Zephyr chest ECG, plus chest IMUs | Valence/arousal SAM after video clips | Affect proxy, not stress | VERIFIED |
| [CLAS](https://doi.org/10.21227/gxc4-aj16) | CC BY, IEEE DataPort open access (free account) | 62 volunteers: ECG, PPG, EDA, ACC (device not read) | Math, logic, Stroop and emotion tasks | Not wrist-confirmed; low | Partly UNVERIFIED |
| [SWELL-KW](https://doi.org/10.17026/dans-x55-69zp) | CC BY-NC-SA 4.0, open on DANS | 25 people, HR/HRV and skin conductance (body, not wrist) | Questionnaires | Not wrist; low | VERIFIED (metadata) |
| [UBFC-Phys](https://doi.org/10.25666/dataubfc-2022-05-05) | CC BY-NC-SA 3.0, "available" | 56 people, E4 BVP and EDA only | Rest, speech, arithmetic | E2 with two channels; page blocked by bot check | UNVERIFIED access |
| [LifeSnaps](https://doi.org/10.5281/zenodo.6826682) | CC BY 4.0, open | 71 people, 4 months, Fitbit plus surveys | Self-reported mood and stress | Hourly/daily summaries; fits E4 not E2 | VERIFIED (DataCite) |
| [Drivedb](https://physionet.org/content/drivedb/1.0.0/), [QoL_Stress](https://physionet.org/content/qol-stress/1.1.0/), [MOVERS](https://physionet.org/content/movers/1.0.0/) | ODC-By / CC BY 4.0 / CC BY-NC-SA | Chest ECG driving; Fitbit Charge 6 30 s ECG scans (66 people); Shimmer lab | Stress ratings not released; phase only; valence/arousal | Not wrist E4 or too short | VERIFIED |

K-EmoCon, Emognition and CLUES are gated (below). No open Nurse-style or AffectiveROAD-style set beyond those listed turned up.

## Group 3: wrist accelerometry, activity and sleep

| Dataset (URL) | Licence, access, size | Subjects, devices | Labels | Fit | Status |
|---|---|---|---|---|---|
| [BIDSleep](https://physionet.org/content/bidsleep-dataset/1.0.1/) | ODC-By, open, 27.9 GB | 47 healthy adults, up to 7 nights, 253 nights. Apple Watch: IHR about 0.2 Hz, 3-axis accelerometer, Unix time. Dreem 2 headband | 30 s Wake, N1, N2, N3, REM from Dreem EEG (device-scored, not PSG) | E1 direct (rhr, activity, movement_var, tod_sin); no rmssd | VERIFIED |
| [Newcastle PSG + GENEActiv](https://doi.org/10.5281/zenodo.1160410) | CC BY 4.0, open | 28 sleep-clinic patients, one night, both wrists, 85.7 Hz, 55 `.bin` files | 30 s PSG scores | E1 accel-only; external sleep check for E2cap's sleep class | VERIFIED (DataCite) |
| [PSGWatch](https://doi.org/10.58132/dcqyo1) | Licence not shown by the API; files unrestricted, 66 GB (`actigraphy.zip` 0.98 GB) | 43 subjects, GENEActiv on both wrists, PSG | AASM staging, 37 of 43 staged | Same use as Newcastle | VERIFIED access, licence UNVERIFIED |
| [ArWISE](https://doi.org/10.5061/dryad.jdfn2z3nm) | CC0, public, 101 GB | 854 people, 20 cohorts, Apple Watch non-dominant wrist. 10 Hz accel/gyro, released as 1 min feature windows | Random-prompt self-labels of 12 activities incl. sleep (3.0%), exercise (4.7%); 37M of 470M points labelled | E2cap (activity slot only; classes need a mapping). Labels are sparse, 5 min before each prompt | VERIFIED |
| [PAMAP2](https://archive.ics.uci.edu/dataset/231) | CC BY 4.0, open | 9 subjects, 3 IMUs (hand, chest, ankle) plus HR monitor | 18 activities | E2act: activity and rhr slots | VERIFIED |
| [WISDM](https://archive.ics.uci.edu/dataset/507) / [HHAR](https://archive.ics.uci.edu/dataset/344) / [MHEALTH](https://archive.ics.uci.edu/dataset/319) | CC BY 4.0, open | 51 / 9 / 10 subjects; smartwatch 20 Hz accel; MHEALTH has wrist IMU and chest 2-lead ECG | 18 / 6 / 12 activities | E2act: activity slot only | VERIFIED |
| [Accelerometry walk/climb/drive](https://physionet.org/content/accelerometry-walk-climb-drive/1.0.0/) | ODbL, open, 798 MB | 32 adults, ActiGraph GT3X+ on wrist, hip, ankles, 100 Hz | walk, stairs, drive, clap | E2act: activity slot only | VERIFIED |
| [NHANES minute-level steps](https://physionet.org/content/minute-level-step-count-nhanes/1.0.3/) | CC0, open, 3.2 GB | 14,693 people; minute MIMS, counts, five step estimates, wear flags | Algorithm wear and sleep (not PSG) | Helps E3/E4, outside the requested list | VERIFIED |
| [Depresjon](https://doi.org/10.5281/zenodo.1219549), [Psykose](https://osf.io/dgjzu/), [HYPERAKTIV](https://osf.io/3agwr/) | CC BY-NC 4.0 / CC BY-NC 4.0 (OSF `license.txt`) / CC BY 4.0; open | Depresjon: 23 patients and 32 controls; Actiwatch-type motor activity. Psykose: schizophrenia. HYPERAKTIV: ADHD | Diagnosis, MADRS | Labels are diagnoses, not sleep or activity; low | VERIFIED (counts for Psykose and HYPERAKTIV UNVERIFIED) |
| [MMASH](https://physionet.org/content/mmash/1.0.0/) | ODbL, open, 25 MB | 22 men, 24 h, chest beat-to-beat HR and accelerometer | Sleep diary, cortisol, melatonin | Chest, not wrist; 22 subjects | VERIFIED |

## Gated, not usable under the project's constraint

| Dataset | Gate |
|---|---|
| MESA actigraphy and sleep, SHHS, MrOS, CFS (NSRR) | "Request Data Access" on [sleepdata.org](https://sleepdata.org/datasets/mesa) |
| DREAMT v2.2 (wearable sleep staging) | PhysioNet restricted DUA; file index returned HTTP 403 |
| K-EmoCon | Zenodo restricted access |
| Emognition | Signed EULA by email |
| CODE full dataset (Uppsala/UFMG) | SciLifeLab restricted access |
| CLUES | Zenodo sharing agreement |
| GLOBEM, CovIdentify, mcPHASES, MIMIC-III-Ext-PPG, MIMIC-IV-ECG-Ext-ICD labels, NCH Sleep, CPS sleep | PhysioNet credentialed |
| KURIAS-ECG, BigIdeasLab step/HR smartwatch, Hospital-activity Bosch, OpenOximetry | PhysioNet restricted |
| UK Biobank | Excluded by the project owner |

## Notes for adapter planning

1. **Cheapest wins**: Stress-Predict and Nurse reuse the E4 adapter used for the wearable-device set. BIDSleep reuses the SleepAccel layout (IHR plus motion plus 30 s labels).
2. **E2 window supply**: check segment length before adding a stress set. Protocol sets with minute-long tasks (CATSA, GalaxyPPG, CogWear, non-EEG) give few windows; Nurse and Stress-Predict give the most.
3. **Label honesty**: BIDSleep is Dreem EEG, not PSG. CODE-15% flags and MIMIC-IV-ECG text are automatic. Nurse stress is event-plus-survey. Keep these named as proxies, as the README already does.
4. **Licence flags**: Icentia11k, WildPPG, Depresjon, Psykose, SWELL-KW, UBFC-Phys and the Lithuanian AF set carry non-commercial terms. That is fine for research. Do not redistribute derived data from them without checking the terms.
