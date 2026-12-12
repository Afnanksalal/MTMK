# Real sensor-fault and signal-quality data for testing CCD v2

Scope: public datasets with real (not simulated) fault, artifact or quality labels for ECG, PPG/BVP, wrist accelerometry, EDA and skin temperature, and whether each also carries a task label on the same recordings. This complements [datasets_ecg_ppg_stress.md](/home/mr_goblin007a_gmail_com/research/mtmk/docs/research/datasets_ecg_ppg_stress.md), which lists Noise Holter DB and BUT QDB only briefly and does not cover label joins.

## How "verified" is defined

VERIFIED means I fetched the landing page or API record in this session and read licence, access, size and label description there. For data already on disk (PTB-XL, MIT-BIH, CinC 2017, Sleep-EDF, NHANES, CAPTURE-24) I counted labels from the local files. For the Segade PPG labels I read only the 128-byte `.npy` headers (shape and dtype) over an HTTP range request; I downloaded no data. UNVERIFIED means a claim comes from a paper or search snippet only.

## Bottom line

1. **Noise Holter DB is the best new test set.** It has 6,255 real Holter segments with per-lead expert quality labels (Clean, N1, N2) and, on the same segments, cardiologist-checked beat labels and rhythm labels (NSR, AF, flutter, VPB and others). It is ODC-By, 92.5 MB and open. It tests ECG1 directly.
2. **Three sources need no download, because the data are already on disk:** PTB-XL's quality columns (5,010 of 21,799 records flagged, ECG12), MIT-BIH's noise marks (687 marks over 48 records, ECG1) and CinC 2017's noisy class (283 records, ECG1). All three are development data for CCD v2, so their results are exploratory.
3. **There are real human PPG artifact masks for WESAD and PPG-DaLiA.** The Segade repository holds per-sample masks for 2,888 WESAD segments and 4,305 PPG-DaLiA segments of 30 s at 64 Hz. These give E2 and E2act a real BVP fault label on recordings that also carry stress and activity labels. The segments carry no subject or time index, so they must first be aligned back to the raw E4 files.
4. **No open dataset has human-labelled wrist non-wear together with a task label.** For E2cap and E1 the options are algorithmic non-wear flags (NHANES), a 10-recording off-wrist set with no licence, and real missingness without labels (LifeSnaps, ExtraSensory).
5. **I found no open dataset with labelled skin-temperature faults.** The only proxy is device temperature in the off-wrist set.

What CCD v2 can and cannot show on these data: its fault detector targets exact repeats (stale values, flatlines, dead leads). Most real artifacts in these sets are noise and motion, which are live signals. The tests below therefore measure two things: whether CCD v2 avoids false fault flags on real noisy-but-live signals, and whether its score defers expert-labelled bad windows more often than C's own confidence does. Real flatlines and lead-off are rare in these sets. PTB-XL `electrodes_problems` (30 records), BUT QDB class 3, and TELE's dry-electrode contact loss are the likeliest places to find them.

## 1. Fault or quality label and task label on the same recordings (ranked)

| # | Dataset | Licence, access, size | Recordings and signals | Fault or quality label, and how it was made | Task label on the same data | Status |
|---|---|---|---|---|---|---|
| 1 | [Noise Holter DB](https://physionet.org/content/noise-holter-database/1.0.0/) | ODC-By 1.0, open, 92.5 MB | 258 patients, 2-lead Holter (SpiderView 200 Hz; SpiderFlash, SpiderSAS, DMS myPatch 256 Hz), 6,255 segments of 4 to 349 s, about 35 h | Per lead: Clean 43.7%, N1 (QRS visible) 36.0%, N2 (QRS not identifiable) 20.3%, plus noise type, labelled by experts. Cohen's kappa 0.83 on 2,166 events | Beats (`.atr`: N, V, S...) adjusted by a cardiologist. Segment events in the header: NSR 3,672, AF 379, flutter 122, AVB 368, VPB 913 and others | VERIFIED |
| 2 | [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (local) | CC BY 4.0, open, 3.0 GB | 21,799 12-lead 10 s ECGs | Columns `static_noise` 3,260, `baseline_drift` 1,598, `burst_noise` 613, `electrodes_problems` 30; 5,010 records have at least one. Free-text lead lists, recorded during curation. The page does not say who annotated them | SCP diagnostic codes (the ECG12 task) | VERIFIED (local count) |
| 3 | Segade PPG artifact masks ([Segade](https://github.com/chengstark/Segade), copy in [SMoLK](https://github.com/SullyChen/SMoLK)) | Segade repo has no licence; SMoLK repo is MIT. Underlying WESAD and PPG-DaLiA data are non-commercial. WESAD arrays 44 MB, DaLiA 53 + 13 MB | E4 BVP at 64 Hz, 30 s segments: WESAD 2,888, PPG-DaLiA train 3,436 and test 869, TROIKA | Per-sample binary artifact mask drawn by human annotators in a web tool (README; annotator count not checked) | Via the original files: WESAD stress, amusement and baseline; PPG-DaLiA activities. **No subject or time index in the arrays**; WESAD's 2,888 segments match about 24 h, close to WESAD's E4 total | VERIFIED (headers, README); alignment UNVERIFIED |
| 4 | [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) (local) | ODC-By, open, 104.3 MB | 48 records of 30 min, 2 leads, 360 Hz | 687 `~` signal-quality marks, made by the original human annotators; the subtype says which lead is noisy (0: 277, 1: 102, 2: 197, 3: 103, -1: 8); 33 `Q` beats | Beat labels and rhythm marks (AFIB, AFL, SVTA, VT...) | VERIFIED (local count) |
| 5 | [CinC 2017](https://physionet.org/content/challenge-2017/1.0.0/) (local) | ODC-By, open | 8,528 AliveCor single-lead records | 283 labelled "noisy" (`~`) by experts | The same label field: N 5,040, A 736, O 2,469. Noisy is a class, not a separate flag | VERIFIED (local count) |
| 6 | UTD Non-EEG ([data](https://physionet.org/content/noneeg/1.0.0/), [artifact labels](https://github.com/IdeasLabUT/EDA-Artifact-Detection)) | Data ODC-By, open, 3.7 (units cut off on the page; MB by context). Labels BSD-3 | 20 subjects, wrist EDA, temperature, ACC, plus HR and SpO2 | Clean or motion-artifact label per 5 s window from 3 EDA experts (`UTD_label_All3.csv`) plus a majority vote. The repo has feature matrices and a groups file but no raw timestamps | 7 protocol stages: relax, physical, cognitive and emotional stress | VERIFIED |
| 7 | Reference-device BVP quality on WESAD, PPG-DaLiA (local) and [GalaxyPPG](https://doi.org/10.5281/zenodo.14635823) | WESAD and DaLiA non-commercial; GalaxyPPG CC BY 4.0 | E4 BVP with chest ECG (RespiBAN; Polar H10 in GalaxyPPG) | Derived, not human: a window counts as faulty when HR from BVP is more than X bpm from ECG HR. X must be fixed in advance | Stress or activity protocol segments | VERIFIED (GalaxyPPG metadata; the method is ours) |
| 8 | [MIT-BIH Noise Stress Test](https://physionet.org/content/nstdb/1.0.0/) | ODC-By, open, 67.6 MB | 12 half-hour records built from MITDB 118 and 119, plus 3 noise records | **Synthetic addition of real recorded noise**: electrode-motion noise added in alternating 2-min blocks at 24, 18, 12, 6, 0 and -6 dB SNR | Original MITDB beat labels | VERIFIED |
| 9 | [CinC 2015 false alarms](https://physionet.org/content/challenge-2015/1.0.0/) | ODC-By, open | 750 training alarms: 2 ECG leads plus PPG and/or ABP, 250 Hz, ICU | True or false alarm, labelled by experts (294 true, 456 false). Many false alarms come from artifact, but the label is alarm truth, not artifact | Alarm type: asystole, bradycardia, tachycardia, VT, VF | VERIFIED |
| 10 | [BUT PPG 2.0.0](https://physionet.org/content/butppg/2.0.0/) | CC BY 4.0, open, 203.3 MB | 3,888 10 s smartphone PPG at 30 Hz, 50 subjects, ECG reference, ACC 100 Hz | Binary quality from experts (usable for HR or not) | Motion context code (rest, pressure, finger moving, walking, coughing, laughing, light change, talking); BP, SpO2, glucose | VERIFIED |
| 11 | [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) (local) | ODC-By, open | 197 nights | "Movement time" epochs (196 annotation entries) and "?" not-scorable epochs (174), scored by humans | Sleep stages (E1eeg) | VERIFIED (local count) |
| 12 | NHANES 2011-14 hourly PAM (local) | Public domain | E3 and E4 inputs | Algorithmic: non-wear minutes (`PAXNWMH`), unknown minutes (`PAXUMH`), QC flag count (`PAXQFH`) per hour. [Codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/PAXHR_G.htm) | HbA1c group (E3), next-day means (E4) | VERIFIED (local columns, codebook) |

## 2. Quality-only datasets (no task label)

| Dataset | Licence, access, size | Signals | Quality label and method | Use | Status |
|---|---|---|---|---|---|
| [CinC 2011 Set A](https://physionet.org/content/challenge-2011/1.0.0/) | ODC-By, open | 1,000 12-lead 10 s ECGs, 500 Hz, recorded by people with varying training | 3 to 18 graders gave each record A to F; 773 acceptable, 225 unacceptable (counted from `RECORDS-*`). Interpretations were collected but are not released as labels | ECG12 detector and deferral test | VERIFIED |
| [BUT QDB](https://physionet.org/content/butqdb/1.0.0/) | CC BY 4.0, open, 4.2 GB (2.2 GB zip) | 18 records of 24 h or more, 15 people, Bittium Faros 180, single lead 1,000 Hz, ACC 100 Hz, free-living | Sample-level classes 1, 2 and 3 (3 = QRS not detectable) from 3 experts plus a consensus; 3 records fully annotated, 15 records annotated in 2 segments of 20 min each | ECG1 detector test; ACC context, no activity labels | VERIFIED |
| [TELE ECG](https://doi.org/10.7910/DVN/QTG0EP) | CC0, Harvard Dataverse | 250 telehealth lead-I ECGs, 500 Hz, dry metal hand electrodes | Artifact mask plus QRS positions from 3 scorers, reconciled as a group; segments under 5 s were merged into the neighbouring artifact | ECG1: closest device type to the CinC 2017 handheld recordings | VERIFIED (DataCite) |
| [EDABE](https://doi.org/10.17632/w8fxrg4pv5.2) | CC BY 4.0, Mendeley, 251 MB | 43 subjects, 74.5 h EDA, Shimmer3 GSR+ at 128 Hz | Per-sample artifact label and an expert-reconstructed clean signal | EDA detector test; placement probably not wrist (UNVERIFIED) | VERIFIED |
| [Off-wrist actimetry](https://github.com/LMicol/offwrist-detection) | **No licence file** | 10 ActTrust 1 recordings, 1 min epochs, accelerometry, device and external temperature, light | Off-wrist periods as logged by the users (column `NA2`) | Only non-wear set found that has temperature; E2cap or E1 detector check | VERIFIED |
| [Icentia11k](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) | CC BY-NC-SA 4.0, open, 1.1 TB | 11,000 patients, patch ECG at 250 Hz | No noise rhythm class on PhysioNet; only `Q` (unclassifiable) beats | Weak proxy; low value | VERIFIED |
| [CSL pulse oximetry artifact labels](https://doi.org/10.5683/SP2/SJAKCB) | CC0, Borealis, 35 KB of labels | Paediatric ICU finger PPG at 125 Hz; signals hosted at bsp.pdx.edu (not checked) | Beat and artifact labels | ICU, not wrist; low value | VERIFIED (labels only) |

Not relevant: [BUT PDB](https://physionet.org/content/but-pdb/1.0.0/) has P-wave and rhythm labels but no quality labels. [MIMIC PERform](https://doi.org/10.5281/zenodo.6807402) (ODbL) has AF labels and reference RR but no quality labels. Both VERIFIED.

## 3. Real missingness without fault labels

| Dataset | What it gives | Status |
|---|---|---|
| [LifeSnaps](https://doi.org/10.5281/zenodo.6826682) (CC BY 4.0) | 71 people, 4 months of Fitbit data with real wear gaps, plus surveys for stress, mood and sleep. Daily and minute summaries, so it fits E4 rather than E2 | VERIFIED (DataCite) |
| [ExtraSensory](http://extrasensory.ucsd.edu/) (no licence stated) | 60 users, phone plus watch, 1-min examples with natural sensor absence and self-reported context labels | VERIFIED (page online) |
| [WSU CASAS smartwatch](https://github.com/WSU-CASAS/smartwatch-data) | 49 Apple Watch users with charging gaps and prompted activity labels; the repo holds only a README, data host not checked | UNVERIFIED |
| [GalaxyPPG](https://doi.org/10.5281/zenodo.14635823) (KAIST, CC BY 4.0) | 24 people, Galaxy Watch 5 and E4 with Polar H10. This is the KAIST Galaxy Watch dataset I could find; its missingness comes from a protocol, not free-living | VERIFIED |
| CAPTURE-24 (local) | No non-wear label. 25% of P001's samples have no annotation, which reflects camera gaps rather than non-wear | VERIFIED (local) |

## 4. Gated or on request (excluded by the constraint)

| Dataset | What it has | Gate |
|---|---|---|
| DeepBeat (Stanford) | Wrist PPG with quality and AF labels on the same windows, the ideal PPG analogue of Noise Holter | Synapse syn21985690, non-commercial data use agreement ([repo](https://github.com/AshleyLab/deepbeat)) |
| USI EDArtifact | In-the-wild E4 EDA with expert artifact labels | "Upon request" ([page](https://pc.inf.usi.ch/datasets/edartifact/)) |
| Skovgaard et al. 2023 non-wear | Free-living accelerometry with non-wear ground truth | Raw data on request ([paper](https://www.nature.com/articles/s41598-023-29666-x)) |
| CapnoBase TBME RR benchmark | 42 cases of 8 min with finger PPG and expert pulse labels; artifact labels UNVERIFIED | Custom click-through agreement on [Borealis](https://doi.org/10.5683/SP2/NLB8IT) |
| MIMIC-III-Ext-PPG, DREAMT (E4 plus PSG) | PPG benchmarks; E4 sleep data | PhysioNet credentialed |

## 5. How each would test CCD v2

Shared protocol: freeze CCD v2 as tagged, score the data blind, then join the quality labels. Report three things. (a) AURC of C against CCD v2 on clean windows and on labelled-bad windows. (b) Recall of bad windows at 80% coverage, i.e. the share of N2 or unacceptable windows that are deferred, for C's confidence against CCD v2. (c) The fault detector's flag rate on clean windows (false positives) and on bad windows. Use subject-level bootstrap as before.

| Model | Primary real-fault test | Secondary |
|---|---|---|
| **ECG1** (CinC 2017 single lead, 9 s at 100 Hz) | **Noise Holter DB**: resample each lead to 100 Hz and cut 9 s windows. Map rhythm to N (NSR), A (AF or flutter) and O (others). Quality per lead gives Clean, N1 and N2 strata on the same windows, so selective risk on the rhythm task can be computed inside each stratum. Treat N2 windows as must-defer. This is the closest real analogue of the stale and block scenarios with a task label | MITDB `~` marks (local, same rhythm map; 48 records, so wide CIs). CinC 2017 noisy class: the share of `~` records deferred at 80% coverage (development data). TELE and BUT QDB: detector false-positive rate on real noise. NSTDB: dose-response of AURC against SNR. Label this one synthetic addition |
| **ECG12** (PTB-XL, 12 leads, 100 Hz) | **PTB-XL quality columns**: stratify the test folds by `static_noise`, `burst_noise`, `baseline_drift` and `electrodes_problems`, and parse the lead lists into a per-lead real fault mask. Test whether fault-to-mask fires on `electrodes_problems` records and whether CCD v2 lowers AURC there. Exploratory, because PTB-XL is development data | **CinC 2011 Set A**: 500 Hz, 10 s, a direct fit after resampling. No diagnosis labels, so measure deferral recall of the 225 unacceptable records and flag rate on the 773 acceptable ones. This set is outside the development data and can be pre-registered |
| **E2** (Empatica wrist, WESAD and wearable-stress) | **Segade WESAD masks**: align each 30 s segment to the raw E4 BVP by cross-correlation (raw data are local), compute the artifact fraction per E2 window, and compare AURC on stress against non-stress by artifact stratum. Do a feasibility check of the alignment first | Reference-device label (BVP HR against chest ECG HR) on WESAD, with the threshold fixed in advance. UTD Non-EEG for EDA artifacts with stress stages; the device differs (Affectiva, not E4), so it needs a channel adapter and is a weak fit. EDABE for EDA detector only |
| **E2act** (PPG-DaLiA) | Segade DaLiA masks (4,305 segments), same alignment. Artifacts correlate with activity, so report results within each activity class | GalaxyPPG E4 BVP with Polar reference and protocol segments |
| **E2cap, E1** (wrist accelerometry) | No open human-labelled non-wear on a task set. NHANES `PAXNWMH` and `PAXQFH` on E3 and E4 can test whether CCD v2 defers hours that the algorithm calls non-wear, but the algorithm is itself a detector, so this measures agreement, not truth | Off-wrist actimetry (10 recordings) for detector precision, including temperature. Sleep-EDF "Movement time" epochs for E1eeg. LifeSnaps for real gap patterns that can be replayed as missingness masks on CAPTURE-24 (real masks, simulated placement) |

## 6. Risks to state up front

- PTB-XL, MIT-BIH, CinC 2017, WESAD and PPG-DaLiA were all used in development, so results on them are exploratory. Only Noise Holter DB, CinC 2011, TELE, BUT QDB and GalaxyPPG are new to CCD v2 and can serve as confirmation.
- The Segade masks are usable only if alignment succeeds. The Segade repo has no licence; cite the paper, use the MIT-licensed SMoLK copy, and keep the non-commercial terms of WESAD and PPG-DaLiA.
- Noise Holter segments were chosen for noise content, so its class balance is not the deployment mix. Report per-stratum results, not one pooled AURC.
- CCD v2's exact-repeat detector may flag clipped Holter or ActTrust signals (the clipping false positive in [RESULTS_CCD2.md](/home/mr_goblin007a_gmail_com/research/mtmk/docs/RESULTS_CCD2.md) section 5). Check its flag rate on clean strata first.
