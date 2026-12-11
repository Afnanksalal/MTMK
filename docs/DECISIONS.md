# Decision log

Newest last. Each entry: date, decision, reason, consequence.

## 2026-12-11

### D1. Public data only
No recruitment, no self-collection, no human subjects. Reason: solo unaffiliated author, no IRB, and the paper must be reproducible by reviewers. Consequence: no clinical cohort, no device validation study.

### D2. Edge-scale models
Parameter budget under 100k, CPU inference under 10 ms per window, TFLite export checked. Reason: the thesis is lightweight temporal models, and the author's machine is 4 vCPU / 16 GB. Consequence: no transformers, no pretraining at scale.

### D3. Four heads, thyroid removed
Sleep `[120,8]`, state/trend `[24,7]`, drift `[30,1]`, personal trend `[168,6]`. Reason: no public dataset carries thyroid labels with wearable signals, so a thyroid head could only be proven on synthetic labels, which is not publishable. Consequence: the paper is about general temporal trend and change under missingness, not disease-specific detection.

### D4. Method name
Coverage-conditioned deferral (CCD). Project name MTMK. Reason: the contribution is what the model does when coverage drops, not a new backbone.

### D5. Missingness representation
NaN plus boolean mask, fixed channel order, no imputation in the pipeline. Reason: silent imputation is the failure mode the paper studies. Consequence: imputation is an explicit baseline, not a default.

### D6. Standardisation
Robust z-score per channel using train-split median and IQR, fit on train only. Reason: wearable channels have heavy tails and artifacts. Consequence: separate min-max export for the edge build.

### D7. Splits
Subject-grouped 70/15/15, seed 1337, dataset-stratified, one-window guard band, frozen manifest with hashes. Reason: leakage is the most common fatal flaw in wearable ML. Consequence: no window from one subject appears in two splits.

### D8. Primary datasets
WESAD, PPG-DaLiA, BIDMC, SleepAccel, Sleep-EDF, PTB-XL, CinC 2017, MIT-BIH, NHANES, CAPTURE-24. Reason: all open, no DUA, CPU-feasible. Consequence: DREAMT is an optional upgrade behind a PhysioNet DUA.

### D9. Project separation
MTMK lives at `/home/mr_goblin007a_gmail_com/research/mtmk`, independent of Nyvra. Reason: no product framing, no brand obligations, clean history for a paper.

### D10. Paper first
Output is an arXiv preprint plus a workshop submission, then a journal extension. Reason: solo, no institution, no lab. Consequence: writing and ablation hygiene matter as much as modelling.
