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

- Dataset survey finished: 40+ candidates checked live, 10 open sets selected.
- Core downloads were still running at handoff. Data lands in `/home/mr_goblin007a_gmail_com/research/edge-missingness/data` and must be moved to `mtmk/data` after completion.
- No loaders, features, splits, or training code exist yet.

## The four tensor contracts

| Head | Shape | Label source |
| --- | --- | --- |
| E1 sleep | `[N,120,8]` | SleepAccel and Sleep-EDF PSG stages |
| E2 state/trend | `[N,24,7]` | WESAD and PPG-DaLiA state proxy |
| E3 drift | `[N,30,1]` | NHANES outcome, 7 days padded to 30 with mask |
| E4 personal trend | `[N,168,6]` | self-supervised next-day forecast |

Canonical channel order: rmssd, sdnn, rhr, skin_temp, spo2, activity, circadian, sleep_duration. Missing is NaN plus mask 0.

## Known weaknesses to keep explicit

- E2 label is a proxy (stress or activity), not a metabolic score.
- E3 is 7 real days padded to 30, so it is secondary.
- E4 has no external label; the target is self-supervised.
- No open dataset has SpO2 plus temperature plus PSG stages together.

## Next steps in order

1. Wait for downloads, verify PhysioNet SHA256SUMS, move data into `mtmk/data`.
2. Write adapters per dataset into the canonical channel order.
3. Cleaning: RR validity, HR range, temp spikes, SpO2 warm-up, sleep epoch aggregation.
4. Windowing per head, masks, frozen subject-grouped splits.
5. Robust scaling, train only.
6. Baselines: zero-fill, mean impute, mask-aware without deferral.
7. CCD head, risk-coverage evaluation, ECE, AURC.
8. Edge export and latency check.
9. Paper.

## Rules that must not drift

- No Nyvra branding or product claims.
- No synthetic data presented as evidence.
- No random window splits.
- No self-standardisation on val or test.
- Report coverage with every metric.
