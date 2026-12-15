# Data expansion plan (status 2026-12-13)

Merged from [`datasets_sleep.md`](datasets_sleep.md), [`datasets_faults.md`](datasets_faults.md), [`datasets_freeliving.md`](datasets_freeliving.md) and [`datasets_ecg_ppg_stress.md`](datasets_ecg_ppg_stress.md) (the four survey notes are kept as written, so they still list sets that were later dropped). Sets are open (no data-use agreement) unless marked. Adapters, tasks and data cards are in [`src/mtmk/adapters/`](../../src/mtmk/adapters/), [`configs/tasks.json`](../../configs/tasks.json) and [`docs/datasets/`](../datasets/); the reasons are in D25 to D33 of [`docs/DECISIONS.md`](../DECISIONS.md). This is a planning record. Results for the new tasks are in [`RESULTS.md`](../RESULTS.md) section 8 and [`RESULTS_V2.md`](../RESULTS_V2.md).

## Tier 1: the planned additions

| Dataset | Planned role | Status | Where it went |
|---|---|---|---|
| Wearanize+ OA (Radboud) | E1 wearable sleep: E4 + home PSG | done, 92 usable nights of 100 | E1multi train; card `docs/datasets/wearanize.md` |
| BIDSleep (PhysioNet) | E1: Apple Watch, 47 people, 253 nights (Dreem labels) | done, 253 nights | E1multi external; card `docs/datasets/bidsleep.md` |
| PSGWatch (Warsaw) | E1: wrist accelerometry + PSG | done, 33 usable nights | E1multi external (accelerometer only); card `docs/datasets/psgwatch.md` |
| Noise Holter DB (PhysioNet) | Real faults with expert quality grades | done | CCD v2 real-fault study (ECG1); card `docs/datasets/noise-holter.md` |
| CinC 2011 set A | Real 12-lead quality labels | done | CCD v2 real-fault study (ECG12); card `docs/datasets/cinc2011.md` |
| Stress-Predict | E2: 35 subjects, WESAD layout | done | E2multi train; card `docs/datasets/stress-predict.md` |
| LifeSnaps (Zenodo) | Natural missingness and E4 personal trend | done, 67 participants with windows | E4fit train; card `docs/datasets/lifesnaps.md` |
| Nurse stress (Dryad) | E2 real-world stress | **dropped** by the owner's decision (D33) | none |

## Gated (needed a signature)

- DREAMT (PhysioNet, restricted data licence 1.5.0): signed and downloaded (`data_64Hz` only, 100 participants). E1multi train. Licence rules: D28.
- NSRR (MESA, MrOS, CFS, STAGES): not requested.
- DeepBeat (Synapse, non-commercial DUA): not requested.

## Dropped parts of accepted datasets

- DREAMT `data_100Hz` (about 93 GB): repeats the E4 channels and adds PSG channels no head uses (D27).
- Wearanize+ raw Parquet nights: each night is verified against the publisher manifest, reduced to E4, ActivPAL and score tracks, then deleted. The full download was abandoned (D27).
- PSGWatch raw PSG (about 65 GB): no head uses it, and it is not a wearable signal (D27).

## Tier 2: not started

- AAUWSS, Newcastle (more wearable + PSG sleep, small).
- Segade PPG artifact masks for WESAD/PPG-DaLiA (real BVP faults; needs alignment to raw files).
- PTB-XL quality columns (already on disk; real per-lead faults, exploratory only).
- CODE-15% (345,779 ECGs, noisy machine labels; large).
- Holter AF sets (SHDB-AF, IRIDIA-AF, LTAFDB, AFDB); Lithuanian long-term ECG + wrist PPG (non-commercial).
- PMData, KAIST Galaxy Watch, Kaggle Fitbit (free-living).

## Gaps nobody filled

No open set has human-labelled wrist non-wear with a task label, and none labels skin-temperature faults.

## Protocol

Confirmation sets follow the rule used for CCD v2: pre-register first, score once, hash the score files before joining labels. Noise Holter and CinC 2011 followed it (tag `ccd2-real-prereg`, result in [`docs/RESULTS_CCD2_REAL.md`](../RESULTS_CCD2_REAL.md)). New training sets enter as new tasks so earlier results stay reproducible (D25).

## Next

Steps 1 and 2 were the open items on 2026-12-13. Both are done: E1multi results and its pooling comparison were committed on 2026-12-14 (commit `d1b570c`; `results/E1multi.json`, `results/pooling.json`), and the DREAMT card reports pooled coverage.

1. ~~DREAMT and BIDSleep finish downloading (`datasets/physionet_queue.sh dreamt bidsleep`), then `mtmk check-data`, `mtmk build E1multi`, `mtmk run E1multi`, `mtmk pooling`.~~ Done.
2. ~~Fill the DREAMT coverage numbers in its card (aggregates only, D28).~~ Done ([`docs/datasets/dreamt.md`](../datasets/dreamt.md)).
3. Any further set needs a role and a task first; see "Adding a dataset" in [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
