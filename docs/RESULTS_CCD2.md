# CCD v2 results

Pre-registration: [`PREREGISTRATION_CCD2.md`](PREREGISTRATION_CCD2.md), frozen in commit `9317ad9` (tag `ccd2-prereg`) before any confirmation data were built or scored. Score-file hashes were committed (`472a6de`, `results/ccd2/score_hashes.json`) before any confirmation label was joined. Every number below comes from `results/ccd2/*.json`; the full tables are in [`RESULTS_CCD2_TABLES.md`](RESULTS_CCD2_TABLES.md). The v1 result (1 better, 6 worse, 40 no different, over 47 Holm-corrected tests) is unchanged and is in [`RESULTS.md`](RESULTS.md).

## 1. Primary result

![CCD v2 primary tests](figures/ccd2_primary.png)


Pre-registered rule: a test succeeds when Holm p < 0.05 and AURC(C) - AURC(CCD2) >= 0.01. The hypothesis needed all four.

| Confirmation set, scenario | AURC C | AURC CCD v2 | Gain [95% CI] | p (Holm) | Success |
|---|---|---|---|---|---|
| Chapman-Shaoxing/Ningbo (45,150 recordings), stale | 0.159 | 0.085 | +0.074 [+0.072, +0.077] | < 0.001 | yes |
| Chapman-Shaoxing/Ningbo, lead I only | 0.247 | 0.189 | +0.058 [+0.054, +0.061] | < 0.001 | yes |
| Georgia (10,292 recordings), stale | 0.083 | 0.070 | +0.014 [+0.011, +0.016] | < 0.001 | yes |
| Georgia, lead I only | 0.117 | 0.127 | -0.010 [-0.014, -0.006] | < 0.001 | **no (worse)** |

**Three of four tests succeed; the pre-registered hypothesis (all four) is not supported.** CCD v2 halves the selective risk under stale values on the Chinese cohort and improves it at the US site, and it beats C under lead-I-only input on the Chinese cohort, but it is significantly worse than C under lead I at the US site.

## 2. Why the Georgia lead-I test fails (ablations, secondary)

The three components can be separated (AURC, Georgia, lead I): C 0.117, C with test-time masking ensemble 0.118, CCD v2 without routing 0.113, CCD v2 0.127, zero-fill model A 0.127. The loss comes entirely from routing unsupported layouts to model A. On PTB-XL and on Chapman/Ningbo, A was better than C on lead I (Chapman accuracy 69.5 against 60.8 percent), so routing helped; at Georgia A is no better than C (74.3 against 75.6 percent) and ranks worse. The shift-aware ranking without routing would have beaten C at Georgia by 0.004, below the pre-registered minimum effect. Routing is a bet that the zero-fill model is more robust to an unseen layout; that bet held at two of three sites.

## 3. Where the gain comes from

| Component (Chapman/Ningbo, AURC) | clean | stale | lead I |
|---|---|---|---|
| C, own confidence | 0.087 | 0.159 | 0.247 |
| C + test-time masking ensemble | 0.089 | 0.164 | 0.248 |
| C + fault-to-mask | 0.077 | 0.081 | 0.247 |
| CCD v2 without routing | 0.078 | 0.084 | 0.221 |
| CCD v2 | 0.079 | 0.085 | 0.189 |

- **Fault-to-mask does most of the work under stale values**: re-labelling repeated runs as missing returns C to its block-gap level. It flagged 100 percent of stale recordings at both sites.
- **It also found real faults in the "clean" Chinese data** (exploratory, not pre-registered). It flagged 1,518 of 45,150 clean recordings (3.4 percent; Georgia 0.1 percent); 97 percent of those contain a lead that is constant for the whole 10 s. C misclassifies 54 percent of them, against 19.5 percent of the rest. Masking these dead leads lowers clean AURC from 0.087 to 0.077.
- **The test-time masking ensemble alone did not help** on the confirmation sets: it was within 0.005 AURC of C in every scenario except the Chapman held-out mixture, where it was worse (0.193 against 0.181). It helped on development tasks where the held-out faults scramble channels (for example E2 swap 0.56 to 0.38).
- **Accuracy changes as well as ranking**, so E-AURC separates them. Chapman stale: E-AURC 0.108 (C) against 0.061 (CCD v2); Chapman lead I: 0.157 against 0.137, i.e. part of the lead-I gain is better ranking, part is A's better accuracy.

## 4. Secondary results on confirmation data

- **Deployment mixture** (50 percent clean, 25 percent block, 12.5 percent stale, 12.5 percent lead I per recording): Chapman/Ningbo AURC 0.112 (C) against 0.099 (CCD v2), better; Georgia 0.078 against 0.086, worse, again because of routing (without routing 0.075). At 80 percent coverage CCD v2 defers every lead-I recording and 8 to 10 percent of the others.
- **Held-out faults never used in design** (flatline at zero, clipping, stale with noise, lead swap, polarity inversion; one per recording in half of them): Chapman 0.181 against 0.174 (better), Georgia 0.105 against 0.106 (no difference, p = 0.09). On the development folds the same faults split: flatline at zero and stale-with-noise improved (PTB-XL -0.049 and -0.007), polarity inversion got worse (+0.051); the masking ensemble is the component that loses there (0.407 against C's 0.346).
- **Clean inputs**: Georgia +0.0013 (worse, p = 0.024), Chapman -0.008 (better, from the dead-lead masking). The cost of v2 on clean in-distribution data is small.
- **UCDDB sleep** (25 nights, secondary as pre-registered): no difference in any scenario (for example stale +0.017, p = 0.29; held-out mix -0.056, p = 0.38). The sample is too small for a selective-prediction claim, as stated in advance.
- **Baselines**: MC dropout tracked C everywhere. The 3-seed ensemble of C was the best method on Georgia lead I (0.108) and was beaten by CCD v2 under stale at both sites (Chapman 0.154 against 0.085).

## 5. Development folds (exploratory; the v1 test folds, not confirmatory)

On the CinC single-lead task, CCD v2 turned the stale collapse around (AURC 0.454 to 0.154, flatline at zero 0.542 to 0.150). On tasks with 5-minute or daily features (sleep, stress, activity, NHANES) it cost 0.002 to 0.007 AURC on clean inputs (up to 0.013 under stale values on E2) and helped strongly on scrambled channels. Clipping is a false-positive case for the run detector on EEG and accelerometry (E1eeg +0.039, E2cap +0.109), because clipped values repeat exactly. Per-task tables: `RESULTS_CCD2_TABLES.md`.

## 6. What the study shows

1. A deferral score that conditions on input faults, rather than on channel coverage alone, can beat a model's own confidence by large margins on unseen sites, but only for faults it can see: stale values (both sites, gains 0.014 and 0.074) and, with a fallback model that is genuinely more robust, unseen layouts.
2. The fallback is the fragile part. Whether routing an unsupported layout to the zero-fill model helps depends on the site; at Georgia it cost 0.010 AURC.
3. Exact-repeat detection catches real dead leads in hospital ECG (3.4 percent of one cohort) that a mask-aware model trusts and gets wrong half of the time.
4. Coverage-only deferral (v1) and test-time masking add little; explicit input checks carry the effect.

## 7. Deviations from the pre-registration

1. Two Chapman/Ningbo recordings (`01/019/JS01052`, `23/236/JS23074`) have malformed WFDB headers and could not be read; they are excluded and logged. The rule is blind to labels and scores.
2. The evaluation code requested accuracy for the regression task E4; bootstrap keys now depend on the task type. No confirmation analysis is affected.
3. E4 development targets were stored in raw units while the model predicts robust-z units; fixed and E4 re-scored. E4 is development-only.

No method, threshold, scenario, comparator or decision rule was changed after the freeze.

## 8. Limits

Faults are simulated on real recordings, except the dead leads in section 3. Labels at the confirmation sites (sinus rhythm statements only = normal) differ from PTB-XL's superdiagnostic normal class. Three seeds. One model architecture. The ECG12 models were trained on one German cohort. No clinical or diagnostic claim.
