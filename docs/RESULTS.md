# First results (2026-12-11)

Full tables with every metric and scenario: `docs/RESULTS_TABLES.md`. Raw numbers: `results/*.json`. Everything below is public data, CPU-trained, three seeds, models of 24k to 28k parameters (cap 100k, asserted in `tests/test_invariants.py`).

## What was run

Baselines **A** zero-fill, **B** median-fill, **C** mask-aware (values plus mask channels, no abstention), plus **C + temperature scaling**, **C ranked by channel presence** (a gate that only looks at how many channels are present), and **CCD**, a selective head conditioned on per-channel presence (SelectiveNet loss, two-sided coverage constraint, target selective coverage chosen on validation AURC from 0.5, 0.8, 0.95). All variants train with the same random missingness augmentation. Scenarios: full, 75, 50 and 25 percent of the available channels, and one contiguous block covering 40 percent of each channel.

| Task | Data | Label | Test subjects | Test windows |
|---|---|---|---|---|
| E1 | SleepAccel | 4-class PSG stage at window end | 4 | 53 |
| E2 | WESAD | stress vs baseline | 2 | 37 |
| E2act | PPG-DaLiA | dynamic vs static activity | 2 | 141 |
| E3 | NHANES 2011-14 | HbA1c ≥ 5.7 percent (adults) | 2,878 (two cycles) | 1,439 |
| E4 | NHANES 2011-14 | next-day mean of activity and algorithmic sleep | 1,396 | 1,396 |

## Findings

1. **The deferral hypothesis is not supported by these data.** CCD is not better than ranking by confidence. AURC (lower is better):
   - E1, 25 percent channels: A 0.358, B 0.407, C 0.432, CCD 0.373. CCD beats C and B here but not A.
   - E1, other scenarios: CCD is within one standard deviation of C. Its std (up to 0.05) is larger than the gaps.
   - E2: CCD is worse than C in every scenario (full 0.059 vs 0.015; block 0.052 vs 0.007).
   - E2act: CCD ties C. At 50 percent channels it is slightly better (0.025 vs 0.033).
   - E3: CCD 0.291 vs C 0.295 (std 0.003 to 0.005). No meaningful difference.
2. **Mask-aware training helps over zero-fill when channels disappear.** E2, 50 percent channels: A has AUROC 0.80, C 0.97. E2act, 25 percent: C 0.85 vs A 0.78 AUROC. B (median fill) is competitive with C on E2, so most of the gain comes from not feeding raw zeros. On E1 the differences are small.
3. **E1 is barely above the majority class.** Accuracy 0.62 vs 0.58 for always predicting "light". AUROC about 0.75 at full channels, about 0.55 at 25 percent. Only three channels exist (rhr, activity, movement_var).
4. **E3 is weak by construction.** AUROC 0.62 from a single daily activity score. Age is not an input, so part of this is an age effect. Not a diagnostic result.
5. **E4 beats persistence, but missingness barely matters.** MAE for activity 0.12 (models) vs 0.29 (persistence); sleep 0.17 vs 0.19. A, B and C are within 0.01 of each other, because only two channels are measured and the weekly rhythm survives dropout.
6. **Selective coverage penalty.** The selection score is not the same as channel coverage, but at these sizes CCD gives no demonstrated gain over a simple confidence ranking or over a presence-only gate (C_gate, which matches C on E1 and E3).

## Leakage found and fixed (reported on purpose)

- E2 first run scored 100 percent at 25 percent channels. WESAD sessions (~90 min) are shorter than the 2 h window, so left padding told the model how far into the session it was, and the protocol order (baseline first) gave the label away. E1 had the same problem (mask-only macro AUROC 0.71, equal to the model). Fix: every window of E1, E2 and E2act now has identical context length and padding (4 h for E1, 15 min for E2). `scripts/mask_control.py` now reports mask-only AUROC: E1 0.47, E2 0.50, E3 0.49 (clean).
- E2act mask-only AUROC is 0.72. This is probably informative missingness (motion removes inter-beat intervals during dynamic activity), not a positional leak. Treat E2act as a task where the mask carries signal.
- CCD v1 had a one-sided coverage penalty, and its selection score saturated at 1.0 for all windows. This was found after looking at test-side numbers. The fix (two-sided constraint from the original method, ranking on the logit, target coverage picked on validation) was applied afterwards and all CCD results reported here come from the fixed version.

## Limits you must keep in the paper

- **Tiny test sets for E1, E2, E2act**: 2 to 4 test subjects. One split, seed 1337. Differences of a few points are not distinguishable from noise. A subject-level cross-validation would be the next step.
- **E2 labels are proxies** (stress, activity), not metabolic state.
- **Windows overlap within subject** (E2 stride 1 min). Subjects never cross splits.
- **Sleep-EDF, CAPTURE-24, PTB-XL, BIDMC, CinC 2017 and MIT-BIH were not used.** Sleep-EDF needs an EEG-only variant outside the 8-channel schema. CAPTURE-24 covers 24 h and cannot give a 7-day E4 window.
- **Stale-value and quantisation scenarios are not implemented.** Only whole-channel and block loss.
- **No TFLite export or latency check yet.** Models are PyTorch. The 10 ms CPU latency requirement is untested.
- **E4 has no deferral.** CCD is implemented for classification only.
- **Channel meaning**: `rhr` in WESAD is mean heart rate from IBI, not resting heart rate. `activity` is g for E1, E2, E2act and MIMS per valid minute for E3 and E4.
