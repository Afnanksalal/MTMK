# CCD v2 plan (draft for approval, not yet frozen)

> **Historical draft (2026-12-12).** This is the proposal written before CCD v2 was frozen. It is not the specification and contains no confirmation evidence. The frozen specification is [`PREREGISTRATION_CCD2.md`](../PREREGISTRATION_CCD2.md) (tag `ccd2-prereg`, commit `9317ad9`); results are in [`RESULTS_CCD2.md`](../RESULTS_CCD2.md) and [`RESULTS_CCD2_REAL.md`](../RESULTS_CCD2_REAL.md); the decisions are D22 and D23 in [`DECISIONS.md`](../DECISIONS.md). The frozen version differs from this draft:
>
> - **Primary family:** four tests, {Georgia, Chapman-Shaoxing/Ningbo (`ecg-arrhythmia`)} x {lead I only, stale}. CPSC 2018 was not used. ECG1 held-out faults were not a primary test; held-out fault types became the secondary `heldout_mix` scenario. UCDDB became a secondary sleep check.
> - **Score:** a SIRC score built from the test-time masking ensemble's confidence and the total-variation distance between zero-fill model A and the C ensemble. Unsupported layouts are routed to A and ranked after every supported window, instead of entering the score as a layout-novelty factor.
> - **Success rule:** the hypothesis needed all four tests to pass (Holm p < 0.05 and AURC gain >= 0.01).
>
> The numbers quoted under "Why v1 failed" are v1 development findings from the four reviews below.

Merged from four independent reports in this folder, each written by a different AI model: [`literature_selective.md`](literature_selective.md) (Claude Opus 5.5), [`design_from_results.md`](design_from_results.md) (GPT-6.2 Sol), [`missing_modality_faults.md`](missing_modality_faults.md) (Claude Sonnet 5.5), [`red_team.md`](red_team.md) (Grok 4.7).

## Why v1 failed (all four agree)

1. Too few validation errors (tens per fold): the coverage weights fitted noise. On E2 it improved its own fitting data (AURC 0.048 to 0.041) and got worse on other validation subjects (0.045 to 0.061).
2. On binary tasks (E2, E2act, E3, ECG12) max probability, margin and entropy rank windows identically, so only the noisy coverage terms changed anything.
3. Channel coverage alone never ranked predictions better than max-softmax in any of the 56 held-out checks.
4. v1 could not see the faults that actually break the model: stale values (marked observed) and channel layouts never seen in training.
5. The literature agrees max-softmax is hard to beat; ensembles are what reliably win.

## CCD v2 (three parts, no labels needed to fit)

1. **Fault-to-mask front end.** Per channel, detect runs of repeated or flat values longer than anything seen in clean training data, and set their mask to 0 (treat them as missing). Thresholds come from training subjects only. Expected: CinC stale (AURC 0.453) should fall towards its block level (0.149).
2. **Confidence from a test-time masking ensemble.** Run C 8 times, each time hiding extra data drawn from the training scenarios, and average. No fitting.
3. **Fixed-form deferral score (SIRC style).** Score = ensemble confidence x a factor that drops for layout novelty (channel pattern never seen in training) and for disagreement between C and zero-fill A. Constants are set from in-distribution statistics, not from errors. On a novel layout the device falls back to model A, which degraded gracefully (lead I: 74 percent against C's 64 percent).

Optional, costs a retraining of every task (about 5 hours CPU): a wider mask curriculum during training, down to a single channel.

## Protocol (what makes the result believable)

- v1 stays reported as is: 1 win, 6 losses, 40 ties.
- The v2 specification is frozen in its own commit (with a hash) before any confirmation data is opened.
- Every v2 choice is made on training and validation subjects only. The existing test folds are development data now.
- New fault types never used in the design are tested: flatline at zero, clipping, repeated value plus noise, lead swap, polarity inversion.
- Primary test is a mixed deployment stream (each window gets a random scenario, including faults), because a per-scenario test cannot reward a fault gate.
- Four pre-registered primary tests, Holm-corrected, success = AURC gain of at least 0.01:
  1. ECG12 models on Georgia 12-lead ECG (10,344 recordings, never used).
  2. ECG12 models on CPSC 2018 (never used).
  3. ECG1 under held-out fault types.
  4. E1 models on UCDDB sleep (never used).
- E-AURC reported next to AURC, so gains from better accuracy and gains from better ranking can be told apart.
