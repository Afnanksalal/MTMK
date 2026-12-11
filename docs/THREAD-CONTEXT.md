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

- Dataset survey finished, 10 open sets selected, all downloaded into `data/` (62 GB, not committed) and audited. See `datasets/AUDIT.md` and `data/STATUS.txt`.
- NHANES lab files (HbA1c etc.) were added because the first download had no E3 label (D11).
- Schema units and clock rules are fixed (D12). Licence stance is paper only (D13).
- Adapters, frozen splits, masked TCN, baselines A to C and CCD exist and ran once (see `docs/RESULTS.md`). CCD did not beat confidence ranking on these data.
- Windows are fixed-context to stop mask leakage (D14). Check `scripts/mask_control.py` after any adapter change.

## The four tensor contracts

| Head | Shape | Label source |
| --- | --- | --- |
| E1 sleep | `[N,120,8]` | SleepAccel and Sleep-EDF PSG stages |
| E2 state/trend | `[N,24,7]` | WESAD and PPG-DaLiA state proxy |
| E3 drift | `[N,30,1]` | NHANES HbA1c group (5.7 percent), adults, 7 days padded to 30 with mask |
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

1. Subject-level cross-validation for E1, E2, E2act (test sets are 2 to 4 subjects).
2. Decide how to treat the weak CCD result: larger data (Sleep-EDF EEG variant, DREAMT), a different selection design, or report as a negative result.
3. Add stale-value and quantisation scenarios.
4. Sleep-EDF EEG-only variant and an external-validation run (BIDMC for HRV reliability).
5. TFLite export and 10 ms latency check.
6. Paper.

## Rules that must not drift

- No Nyvra branding or product claims.
- No synthetic data presented as evidence.
- No random window splits.
- No self-standardisation on val or test.
- Report coverage with every metric.
