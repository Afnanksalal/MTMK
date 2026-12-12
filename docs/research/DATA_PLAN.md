# Data expansion plan (draft, nothing downloaded yet)

Merged from `datasets_sleep.md`, `datasets_faults.md`, `datasets_freeliving.md` and `datasets_ecg_ppg_stress.md`. All sets below are open (no data-use agreement) unless marked.

## Tier 1: fixes the biggest weaknesses

| Dataset | Fixes | Size | Licence |
|---|---|---|---|
| Wearanize+ OA (Radboud) | E1 wearable sleep: E4 + home PSG, 98 nights, 7 of 8 slots | to check | CC BY 4.0 |
| BIDSleep (PhysioNet) | E1: Apple Watch, 47 people, 253 nights, clock time (Dreem labels, separate cohort) | small | ODC-By |
| PSGWatch (Warsaw) | E1: wrist accelerometry + PSG with ECG, 43 people | to check | CC BY 4.0 |
| Noise Holter DB (PhysioNet) | Real faults with task labels: 6,255 Holter segments, expert quality per lead + rhythm | 92.5 MB | ODC-By |
| CinC 2011 Set A | Real 12-lead quality labels, held-out ECG12 check | small | ODC-By |
| Nurse stress (Dryad) | E2 real-world stress: 15 nurses, ~1,250 h E4 | to check | CC0 |
| Stress-Predict | E2: 35 subjects, WESAD layout | small | MIT |
| LifeSnaps (Zenodo) | Natural missingness + E4 personal trend: 71 people, ~9 weeks Fitbit | to check | CC BY 4.0 |

## Tier 2: strengthens results

- AAUWSS, Newcastle (more wearable + PSG sleep, small).
- Segade PPG artifact masks for WESAD/PPG-DaLiA (real BVP faults; needs alignment to raw files).
- PTB-XL quality columns (already on disk; real per-lead faults, exploratory only).
- CODE-15% (345,779 ECGs, noisy machine labels; large).
- Holter AF sets (SHDB-AF, IRIDIA-AF, LTAFDB, AFDB); Lithuanian long-term ECG + wrist PPG (non-commercial).
- PMData, KAIST Galaxy Watch, Kaggle Fitbit (free-living).

## Gated (needs your signature or a request)

- DREAMT (PhysioNet, free account + online DUA, no institution): 100 patients, E4 + full PSG. Best single sleep addition.
- NSRR (MESA, MrOS, CFS, STAGES): formal request; site under review.
- DeepBeat (Synapse, non-commercial DUA): wrist PPG with quality + AF labels.

## Gaps nobody filled

No open set has human-labelled wrist non-wear with a task label, and none labels skin-temperature faults.

## Protocol

New datasets used as confirmation sets for CCD v2 (Noise Holter DB, CinC 2011, new sleep sets) follow the same rule as before: pre-register first, score once, hash before joining labels.
