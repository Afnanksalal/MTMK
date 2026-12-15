# Results: CCD v2 on real sensor faults

The [pre-registered study](PREREGISTRATION_CCD2_REAL.md) is tagged `ccd2-real-prereg`. Commit `25a61a6` records the score-file hashes before grade joins. Evaluation verified those hashes. See the [full tables](RESULTS_CCD2_REAL_TABLES.md) and [aggregate JSON](../results/ccd2_real/evaluation.json).

## Primary result

![CCD v2 on real sensor faults](figures/ccd2_real_faults.png)


The hypothesis is **not supported**: 1 of the 3 pre-registered tests succeeded.

| Test | AUROC C | AUROC CCD2 | Gain | 95% CI | Holm p | Result |
|---|---|---|---|---|---|---|
| Noise Holter, N2 vs Clean | 0.564 | 0.544 | -0.020 | [-0.062, 0.019] | 0.31 | fail |
| Noise Holter, N1 vs Clean | 0.620 | 0.576 | -0.044 | [-0.089, 0.000] | 0.11 | fail |
| CinC 2011 set A, unacceptable vs acceptable | 0.494 | 0.724 | +0.230 | [0.195, 0.266] | 0.0006 | pass |

AUROC is for ranking faulty recordings first by deferral (minus confidence). 0.5 is chance.

## What the two datasets show

**CinC 2011 (12-lead, phone-acquired, graders' acceptability).** C's confidence carries no information about acceptability (AUROC 0.49). CCD v2 does (0.72), and the components explain why. The fault mask relabels flat leads as missing (it flags 40 percent of unacceptable and 0.1 percent of acceptable recordings). The layout check then marks recordings with dead or over-range leads as unsupported (54 percent of unacceptable, 0.6 percent of acceptable), and those rank after every supported recording. The gain holds on recordings with no missing input value (+0.25, [0.17, 0.33]; 54 unacceptable, 712 acceptable), where only the fault mask can see the fault.

A trivial ranker does better on the full set: the share of missing input values reaches AUROC 0.86, against 0.72 for CCD v2. Most unacceptable recordings in this set contain out-of-range samples, and counting them is enough. CCD v2 beats C, as pre-registered, but it does not beat a simple quality check on this kind of fault.

**Noise Holter (single-lead Holter, expert noise grades).** The faults here are mostly additive noise: mid- and high-frequency noise and baseline wander, in 93 percent of noisy windows. CCD v2 does not detect them, and it ranks slightly worse than C. Its fault mask targets stuck and flat signals and fires on almost nothing (0.0 percent of noisy records, 0.7 percent of clean). Its disagreement term between models A and C adds noise to the ranking rather than signal. The strongest ranker is the probability C assigns to its own `noisy` class (AUROC 0.85 for N2 vs Clean), which ECG1 learned from CinC 2017. The test-time masking ensemble alone (C-TTME) gives a small, consistent gain over C (+0.029 for N2, +0.009 for N1).

## Interpretation

- CCD v2's advantage on real data is confined to the fault type it was built for: dead, flat or missing leads in multi-lead recordings. There the advantage is large over the model's own confidence, but not over a direct count of missing values.
- On additive noise, CCD v2 adds nothing over confidence. A model trained with an explicit noise class detects noise far better than any confidence-based deferral rule tested here.
- Taken with `docs/RESULTS_CCD2.md` (3 of 4 simulated-fault tests passed), the evidence supports CCD v2 as a guard against structural input faults. It does not support it as a general fault detector.

## Limits

The endpoint ranks recordings by fault grade. It uses human quality grades without diagnostic labels. Noise Holter does not name the leads or device. The analysis treats CinC 2011 recordings as independent because person identifiers are unavailable. See the [pre-registration](PREREGISTRATION_CCD2_REAL.md).
