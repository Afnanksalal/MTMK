# Thread context (handoff brief)

Updated 2026-12-14. Use this to start a fresh thread in the MTMK project without re-reading the old chat.

## What MTMK is

A solo, public-data ML study of how lightweight wearable models should behave when sensor channels go missing. Core question: does coverage-conditioned deferral (abstain or widen uncertainty) beat imputation and post-hoc calibration at deciding which predictions to keep? Paper-first, no product, no clinical claims.

## Where things are

- Project root: `/home/mr_goblin007a_gmail_com/research/mtmk`; environment `.venv`; command `.venv/bin/mtmk` (run `mtmk --help` for the steps).
- Design and methods: `docs/DESIGN.md`, `docs/METHODS.md`. Decisions D1 to D35: `docs/DECISIONS.md`.
- Results: `docs/RESULTS.md` (v1 and added tasks), `docs/RESULTS_CCD2.md` (v2, simulated faults), `docs/RESULTS_CCD2_REAL.md` (v2, real faults); tables in the `*_TABLES.md` files; numbers in `results/*.json`.
- Pre-registrations: `docs/PREREGISTRATION_CCD2.md` (tag `ccd2-prereg`), `docs/PREREGISTRATION_CCD2_REAL.md` (tag `ccd2-real-prereg`).
- Datasets: `datasets/MANIFEST.md` (inventory), `datasets/AUDIT.md` (what the files contain), `docs/datasets/*.md` (one card per added dataset), `configs/datasets.json` (expected file counts, checked by `mtmk check-data`).
- Downloads: `datasets/download_core.sh <name>`, `datasets/fetch_one.sh` (resuming fetcher), `datasets/physionet_queue.sh` (sequential PhysioNet queue), `datasets/wearanize_extract.py`.
- Data plan and surveys: `docs/research/DATA_PLAN.md` (status of every planned dataset). Reproduction steps: `docs/REPRODUCE.md`. Contribution rules: `CONTRIBUTING.md`.

## Current state

- **v1 (nine tasks).** Pipeline complete: 123 jobs trained and evaluated, bootstrap CIs, signal pipeline validated, TFLite exports checked. Primary hypothesis (CCD beats C at selection under missingness) not supported: 1 of 47 Holm-corrected tests in favour, 6 against. Mask-aware models break on single-lead ECG and stale values; zero-fill degrades gracefully. The v1 family is frozen at the original nine tasks (`primary_family_tasks`, D25). Earlier first-pass results are withdrawn (D21).
- **CCD v2, simulated faults (tag `ccd2-prereg`).** 3 of 4 pre-registered tests pass on untouched Georgia and Chapman/Ningbo ECG (stale at both sites, lead I at Chapman). Georgia lead I fails because routing to the zero-fill model hurts there.
- **CCD v2, real faults (tag `ccd2-real-prereg`).** 1 of 3 tests pass. CinC 2011 set A: CCD v2 AUROC 0.72 against 0.49 for C (dead and out-of-range leads), but a plain count of missing values reaches 0.86. Noise Holter: CCD v2 adds nothing over C (additive noise); C's own `noisy` class probability ranks noise best (0.85 for N2 vs Clean). Evidence supports CCD v2 as a guard against structural input faults, not as a general fault detector.
- **Added tasks (2026-12-12).** Eight adapters were added: DREAMT, Wearanize+, PSGWatch, BIDSleep, Stress-Predict, LifeSnaps, Noise Holter, CinC 2011 (D26). New tasks: E1multi, E2multi and E4fit, all trained and evaluated.
  - E2multi (WESAD, wearable-stress, Stress-Predict; 1,693 windows, 85 subjects): Stress-Predict is hard (C accuracy 61 percent on its own windows, baseline 51); pooled C accuracy 75 percent against 88 percent for E2. On identical windows pooling did not help the original datasets (WESAD -0.008 accuracy [-0.071, 0.048]) and hurt under block loss (WESAD -0.098 [-0.172, -0.025]). CCD v1 again did not beat C. Median-fill B ranked at least as well as mask-aware C.
  - E4fit (LifeSnaps Fitbit data; 3,513 windows, 67 participants, real gaps): mask-aware C beats zero-fill A and median-fill B in every scenario (full-coverage AURC 0.211 against 0.241 and 0.227); the 3-seed ensemble is the best selector (0.201); CCD v1 is not different from C.
  - E1multi (SleepAccel, HMC, DREAMT, Wearanize+; 25,474 windows, 370 people; external PSGWatch and BIDSleep, 17,405 windows, 80 people): C accuracy 62.1 percent (balanced 0.46). Pooling helped SleepAccel (+0.044 accuracy [0.019, 0.072], AURC -0.085) and left HMC unchanged. External: PSGWatch 62.9 percent, BIDSleep 56.0 percent. The 3-seed ensemble is the best selector everywhere; CCD v1 never beats C.
  - Source: `docs/RESULTS.md` section 8, `results/E1multi.json`, `results/E2multi.json`, `results/E4fit.json`, `results/pooling.json`.
- **MTMK v2 dual track (D35).** The code trains fold-specific high-capacity teachers and masked edge students, with a raw edge ablation and sequence decoding on natural trajectories. The CPU benchmark and local export status are tracked separately in `results/v2/` and `artifacts/export_v2/`; see `docs/REPRODUCE.md`.
- **Downloads complete.** DREAMT (`data_64Hz`, 103/103 files) and BIDSleep (761/761 files) passed PhysioNet's checksums. Long PhysioNet downloads run as user services (`systemd-run --user`, see REPRODUCE), with one writer per file (`fetch_one.sh`) or parallel byte ranges for project zips (`fetch_ranges.sh`). DREAMT values must not enter the repository (D28).
- **Dropped.** Nurse stress (Dryad) by the owner's decision (D33). DREAMT `data_100Hz`, Wearanize+ raw Parquet nights and PSGWatch raw PSG were never kept (D27).
- **Data check.** `mtmk check-data` passes for every dataset (all entries, STATUS lines, no partial or failed downloads).

## The four tensor contracts

| Head | Shape | Label source |
| --- | --- | --- |
| E1 sleep | `[N,120,8]` | PSG stages: SleepAccel, HMC, Wearanize+ and DREAMT (E1multi); Sleep-EDF through the E1eeg variant |
| E2 state/trend | `[N,24,7]` | WESAD, PhysioNet stress and Stress-Predict (stress), PPG-DaLiA (activity), CAPTURE-24 (behaviour) |
| E3 drift | `[N,30,1]` | NHANES HbA1c group (5.7 percent), adults, up to 30 daily scores, NaN where absent |
| E4 personal trend | `[N,168,6]` | self-supervised next-day forecast (NHANES; LifeSnaps in E4fit with Fitbit units) |

Canonical channel order: rmssd, sdnn, rhr, skin_temp, spo2, activity, circadian, sleep_duration. Missing is NaN plus mask 0.

## Known weaknesses to keep explicit

- E2 label is a proxy (lab stress or activity), not a metabolic score.
- E3 is 7 real days padded to 30, so it is secondary.
- E4 has no external label; the target is self-supervised. E4fit is a small cohort (67 participants) with overlapping windows.
- No open dataset has SpO2 plus temperature plus PSG stages together.
- SleepAccel has no clock time and no RR; PSGWatch is accelerometer only; Wearanize+ has no usable rmssd or sdnn (BVP-derived values do not match ECG).
- Sleep-EDF has no HR, HRV, SpO2 or wrist motion, so E1 on it is the EEG-only variant.
- BIDSleep labels come from a Dreem headband, not PSG.
- E3 uses an activity-only input and a lab-group label, an association not a diagnosis.

## Next steps in order

1. Wait for DREAMT and BIDSleep; then `mtmk check-data`, `mtmk build E1multi`, `mtmk run E1multi`, `mtmk aggregate E1multi`, `mtmk pooling`, and add E1multi to `docs/RESULTS.md` section 8 (aggregates only for DREAMT).
2. Paper draft from `docs/RESULTS.md`, `docs/RESULTS_CCD2.md` and `docs/RESULTS_CCD2_REAL.md`. Frame CCD as a negative result for v1, a partial positive for v2 on structural faults (3 of 4 simulated, 1 of 3 real), and a missing-value count as the baseline any fault detector has to beat.
3. Any v3 (for example routing chosen per site) needs fresh, untouched data and a new pre-registration.

## Rules that must not drift

- No product branding or product claims.
- No synthetic data presented as evidence.
- No random window splits.
- No self-standardisation on val or test.
- Report coverage with every metric.
- Never delete data under `data/` or `artifacts/`.
