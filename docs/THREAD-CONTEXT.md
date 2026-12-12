# Thread context (handoff brief)

Written 2026-12-11 at the end of the Nyvra-bound conversation. Use this to start a fresh thread in the MTMK project without re-reading the old chat.

## What MTMK is

A solo, public-data ML study of how lightweight wearable models should behave when sensor channels go missing. Core claim: coverage-conditioned deferral (abstain or widen uncertainty) beats imputation and post-hoc calibration. Paper-first, no product, no clinical claims.

## Where things are

- Project root: `/home/mr_goblin007a_gmail_com/research/mtmk`
- Design: `docs/DESIGN.md`
- Decisions: `docs/DECISIONS.md`
- Dataset inventory: `datasets/MANIFEST.md`
- Download script: `datasets/download_core.sh`
- Reading list: `docs/READING.md`

## Current state

- Pipeline complete and run end to end: 13 downloads (checksum-verified where published), 9 tasks built, 123 jobs trained and evaluated, results aggregated with subject-level bootstrap CIs, signal pipeline validated, TFLite exports checked. See `docs/RESULTS.md`.
- Primary hypothesis (CCD beats C at selection under missingness) not supported: 1 of 47 Holm-corrected tests in favour, 6 against.
- Robustness finding: mask-aware models break on single-lead ECG and stale values; zero-fill degrades gracefully.
- All earlier first-pass results are withdrawn (D21).
- CCD v2 pre-registered (tag ccd2-prereg) and confirmed on untouched Georgia and Chapman/Ningbo ECG: 3 of 4 primary tests pass (stale at both sites, lead I at Chapman); Georgia lead I fails because routing to the zero-fill model hurts there. See docs/RESULTS_CCD2.md.

## The four tensor contracts

| Head | Shape | Label source |
| --- | --- | --- |
| E1 sleep | `[N,120,8]` | SleepAccel and HMC PSG stages; Sleep-EDF through the E1eeg variant |
| E2 state/trend | `[N,24,7]` | WESAD and PhysioNet stress (stress), PPG-DaLiA (activity), CAPTURE-24 (behaviour) |
| E3 drift | `[N,30,1]` | NHANES HbA1c group (5.7 percent), adults, up to 30 daily scores, NaN where absent |
| E4 personal trend | `[N,168,6]` | self-supervised next-day forecast |

Canonical channel order: rmssd, sdnn, rhr, skin_temp, spo2, activity, circadian, sleep_duration. Missing is NaN plus mask 0.

## Known weaknesses to keep explicit

- E2 label is a proxy (stress or activity), not a metabolic score.
- E3 is 7 real days padded to 30, so it is secondary.
- E4 has no external label; the target is self-supervised.
- No open dataset has SpO2 plus temperature plus PSG stages together.
- SleepAccel has no clock time and no RR, so circadian, tod_sin, rmssd and sdnn are missing there.
- Sleep-EDF has no HR, HRV, SpO2 or wrist motion, so E1 on it is the EEG-only variant.
- E3 uses an activity-only input and a lab-group label, an association not a diagnosis.

## Next steps in order

1. Paper draft from `docs/RESULTS.md` and `docs/RESULTS_TABLES.md`; frame CCD as a negative result with the validation-error diagnosis.
2. Paper framing: v1 negative, v2 pre-registered 3/4 with the routing failure explained by ablation; dead-lead detection in real data as a secondary finding. Any v3 (for example routing chosen per site) needs fresh, untouched data.
3. Larger wearable PSG cohort for E1 if a data-use agreement becomes acceptable (DREAMT).

## Rules that must not drift

- No Nyvra branding or product claims.
- No synthetic data presented as evidence.
- No random window splits.
- No self-standardisation on val or test.
- Report coverage with every metric.
