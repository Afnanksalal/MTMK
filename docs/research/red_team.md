# Red team: CCD after a failed primary test

> **Historical review (2026-12-12).** This is one of four independent reviews written before CCD v2 was frozen (see [`CCD_V2_PLAN.md`](CCD_V2_PLAN.md)). The v2 protocol in section 4 is a recommendation. The protocol that was frozen and run is [`PREREGISTRATION_CCD2.md`](../PREREGISTRATION_CCD2.md). It adopted the four-test ECG family, the 0.01 AURC minimum and Holm correction, and used three seeds instead of five. Results are in [`RESULTS_CCD2.md`](../RESULTS_CCD2.md).

Reviewed against [`README.md`](../../README.md), [`docs/RESULTS.md`](../RESULTS.md), [`docs/METHODS.md`](../METHODS.md), [`docs/DECISIONS.md`](../DECISIONS.md), [`docs/DESIGN.md`](../DESIGN.md), and [`results/primary_family.json`](../../results/primary_family.json), as they stood on 2026-12-12. No code or data were changed. The 47 Holm tests are real: CCD minus mask-aware confidence (C) in AURC is significantly negative once (ECG1 block, difference −0.0033, Holm p = 0.034), significantly positive six times, and null 40 times. Seven further cells look favourable before multiplicity correction and die under Holm, five of them on E4 with absolute differences around 0.001.

## 1. What a redesign may and may not do

The test folds have been scored. They are development data now. Anything learned from them, including the E2 fold-0 re-fit and the lead-I and stale collapses, can motivate a new hypothesis. It cannot be the evidence for that hypothesis.

Legitimate:

- Leave the v1 table alone. The pre-specified family stays 1 / 6 / 40. Do not drop E3, E2act, quantisation, or the six losses and call the remainder the primary analysis.
- Use the seen folds to choose a mechanism, a feature, and a model class. Label every new number on those folds exploratory.
- Freeze v2 before any confirmation file is summarised: hypothesis, features, architecture, label map, scenarios, baselines, primary family, minimum effect, seeds, and the analysis code. A pushed commit with the protocol and no confirmation metrics is the minimum; an OSF registration is better. D18 says the logistic CCD was frozen before scoring, but the specification and the result files land in the same commits (`1c74d0c`, `bea5272`). A reviewer cannot verify that freeze.
- Fit and select only on training and validation subjects of the current datasets. Nested out-of-fold predictions on training subjects are allowed. The old test subjects are an exploratory sanity check only, with no confirmatory p-value.
- Score each confirmation dataset once. A loss is the result. A third method needs a dataset that is still sealed.
- Publish v1 beside v2. v2’s claim is only as strong as the sealed run.

Not legitimate:

- Retuning CCD on the same 47 cells and quoting a new Holm p-value.
- Promoting the unadjusted E4 or lead-I cells, or the single ECG1 block win, to “the” result. That win is 0.003 AURC.
- Changing coverage, the loss, or the scenario list after seeing confirmation accuracy.
- Treating “downloaded” as “still confirmatory” once a label balance, an accuracy, or a learning curve has been computed. Commit `282cd50` only adds UCDDB and the MIT-BIH Polysomnographic Database to the downloader. That does not burn them. The next summary statistic will.

A reviewer accepts two tables: the failed pre-specified test, then one pre-registered shot on data the method was not tuned on. A paper that reads as if the winning variant was the plan all along will be rejected.

## 2. Is the current result publishable?

As a methods paper whose method beat max-softmax, no. It did not. The negative result is about a logistic selector fit on validation sets with few errors, not about every way of conditioning on coverage. SelectiveNet was worse than C in 50 of 56 task-scenario pairs. Ensembles, where they exist, were the best selector. The stated failure mode (too few validation errors; only E4, with about 1,100 validation participants, moved before correction) is what a small-sample logistic regression is expected to do. Overturning an unpublished selector is a note, not a main-track contribution.

The finding worth publishing is the brittleness. On PTB-XL lead I, which training never saw, C falls to 64 percent accuracy and AURC 0.186 while zero-fill stays at 74 percent and 0.124. On CinC with stale values marked fresh, C falls to 47 percent and AURC 0.453 while zero-fill stays at 72 percent and 0.153. PTB-XL stale moves the same way, from 80 to 75 percent. CCD does not repair this: it was fit on full, channel-drop, and block inputs, and stale was defined to look fully observed. A model handed a mask will fail when the mask lies or the layout is new. That is expected extrapolation. It is a result if the paper says so and shows zero-fill degrading more gracefully.

Venue:

- Workshop, yes, if the lead sentence is the failed primary test plus this brittleness, and the claims stay non-diagnostic. An ML4H workshop, a reliability or shift workshop, or a short CinC or EMBC paper matches the evidence. D10’s order (preprint, then workshop, then a journal) is right.
- NeurIPS, ICML, ICLR, or the ML4H or CHIL main track, no. One architecture, one seed on the tasks that drive the Holm losses, simulated faults, proxy labels, no external selective comparison, and a primary effect that is either “CCD is worse” or a 0.003 AURC win. Main-track negative-result papers overturn a method other groups rely on, with tight controls. This does not.

Do not use v2 to rescue a main-track v1. Write v1. Run v2 as a pre-registered study.

## 3. What a reviewer will attack, and the cheap fixes

**The family and the effect sizes.** Forty-seven tests mix sleep, lab stress, a near-ceiling activity task (E2act accuracy 0.981), an HbA1c association (AUROC 0.62), a regression MAE, and ECG. E1eeg’s three significant losses are AURC gaps of 0.003 to 0.005. E4’s unadjusted gains are about 0.001. Quantisation is in the family even though CCD cannot see bit depth. In the write-up, quote risk at 80 percent coverage beside every Holm-significant cell, and state that channel and block dropout were training conditions. The out-of-support claims are stale, quantisation, limb leads, and lead I. Do not delete cells from the published family.

**Seeds.** Five of the six losses are single-seed (E1, E1eeg). D19 reports seed variance only for E2, E2act, and ECG12. Gaps this small can flip with the initialisation. Cheapest experiment that changes a review: three seeds on E1 and E1eeg only. If the sign flips, say so.

**Baselines.** Temperature scaling, a presence gate, MC dropout, a 3-seed ensemble on three tasks, and SelectiveNet. The ensemble was not run on the tasks that reject CCD. MC dropout stays within 0.002 AURC of C almost everywhere, so a v2 that does not beat it has not beaten the obvious control. Say that in the abstract. Do not imply ensembles were compared on all nine tasks.

**Datasets and leakage.** E1 pools SleepAccel and HMC, which lack different channels, so the mask can identify the dataset. D14 requires the mask-only control near 0.5; put that number in the paper. E2 stress is mostly WESAD (the second cohort adds 38 stress windows). E2act has 15 subjects. E3 is one daily activity score and a 5.7 percent lab cut. The disclaimer fails if the abstract still sounds like screening. Sleep-EDF telemetry checks accuracy, not selective prediction. Keep E3 out of any future primary family.

**The detector.** The R-peak threshold was chosen on MIT-BIH. Sensitivity 99.47 percent and positive predictivity 99.53 percent are in-sample. The README leads with them. BIDMC (heart-rate MAE 0.47 bpm against ECG) is the held-out number, and PPG RMSSD is not interchangeable (+9.6 ms). Cheap fix: move the MIT-BIH figures to a clause that says “threshold fit on this set.”

**Simulated faults.** Channel drop and block gaps are the conditions C was trained on. Real dropouts track motion, contact, and sometimes the label. Cheap fix on data you already have: score windows that are already NaN (docked sensor, nonwear) as an exploratory slice. Do not tune v2 on that slice and then call it confirmation.

**Process.** D15 records an earlier CCD that was run and inspected before it was replaced. That is disclosed. Combined with the unverifiable D18 freeze, a hostile reviewer will treat the project as post-hoc. The defence is the unchanged 1 / 6 / 40 table.

## 4. A v2 protocol that would survive review

Aim at the failure you actually saw. Coverage features cannot see a value that is stale but marked present, and they were never shown a lead-I layout. v2 is a shift-aware score, not a more flexible fit on the same validation slices.

**Hypothesis, one sentence, frozen.** On recordings from a new site, under lead-I-only input and under stale-as-fresh input, a score that uses the base model’s confidence plus an explicit staleness feature and an explicit layout feature has lower AURC than max-softmax of the mask-aware model, by a pre-set margin.

**Minimum effect.** Holm p < 0.05 is not enough. Require an AURC reduction of at least 0.01, or at least one percentage point of risk at 80 percent coverage. The v1 ECG1 win would fail this bar.

**Selector.** Prefer a closed-form penalty: confidence, minus a term when the observed-channel set never occurred in training, minus a term when a run of samples is flat or repeated. A learned model, if used, is fit on nested out-of-fold predictions from training subjects, regularised, and only where there are thousands of subjects. Do not fit it on a 15 percent validation slice with a 3 to 10 percent error rate. Freeze the formula before confirmation. Required baselines: v1 CCD, max-softmax of C, max-softmax of zero-fill, MC dropout, and a 3-seed ensemble on the confirmation task.

**Development.** Penalty constants come from validation subjects of the current tasks only.

**Primary family, four tests.** One ECG dataset, two scenarios (lead I, stale), and a second ECG dataset with the same two scenarios. Holm across those four only. Sleep is secondary.

**Confirmation sets, checked December 2026.**

- Georgia, primary. PhysioNet Challenge 2021 v1.0.3 public training slice: 10,344 twelve-lead recordings, 500 Hz, 5–10 s, southeastern United States. The package licence is CC BY 4.0. The other 10,328 Georgia recordings were never released. Official reduced-lead validation and test sets were not released either, so lead drop is your frozen simulation, not the challenge’s hidden test. Exclude PTB (516) and PTB-XL (21,837) in that same package. They are the development distribution.
- One Chinese set, co-primary, chosen now and not swapped. Either CPSC 2018 public training (6,877 recordings, 500 Hz, 6–144 s, eleven hospitals; its original test set was never released; CPSC-Extra’s 3,453 recordings are the same source) or Chapman-Shaoxing plus Ningbo. The standalone record `ecg-arrhythmia` v1.0.0 is that union: 45,152 recordings, 10 s, 500 Hz, dual-read labels, CC BY 4.0, on the public open bucket, the same people as the challenge’s Chapman (10,247) and Ningbo (34,905) folders. Use it once. Freeze sinus rhythm versus any other statement, SNOMED code written down, before any accuracy.
- UCDDB, secondary sleep check only. Open, no account, ODC-By 1.0, 25 full nights plus a three-channel Holter, St Vincent’s Dublin, suspected sleep-disordered breathing. Not a wrist study. N = 25 will not carry a selective-prediction claim. Pre-specify one scenario and report the interval.
- MIT-BIH Polysomnographic Database (`slpdb`), do not use as an endpoint. Open, ODC-By 1.0. The current abstract says sixteen recordings from men at Beth Israel; the file set is widely cited as eighteen files from sixteen men, two recorded twice. Same hospital family as the arrhythmia database the detector was tuned on. A sanity check at most, pre-specified, with no p-value in the abstract.

Challenge 2021’s page serves a public `wget` under CC BY 4.0, but its AWS instructions ask for credentials, unlike UCDDB’s public bucket. If a login wall appears, use `ecg-arrhythmia` plus a CPSC training mirror, and still drop every PTB-XL record. Hidden challenge test sets are not a workaround. SHHS and MESA need data-use agreements and would break the public-only rule.

**Analysis.** Subject-level cluster bootstrap, paired, two-sided, seeds fixed at five, report the seed standard deviation beside the mean. One run. No optional stopping. No second look that changes the score.

**Paper.** Table 1: v1, 1 / 6 / 40, unchanged. Table 2: exploratory only (few validation errors, mask-trust under stale and unseen layouts, and the E2 fold-0 re-fit, which already touched held-out subjects). Table 3: the four confirmation tests against the minimum effect. Faults on the confirmation recordings are still simulated, label quality varies by source, and nothing here is a diagnostic claim.

If table 3 fails the margin, v2 failed. Write that down. Do not open a fifth dataset.
