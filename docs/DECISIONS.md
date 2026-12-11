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

### D11. E3 label
NHANES `GHB_G/H` HbA1c (`LBXGH`), adults 18+, binary group at 5.7 percent. Fasting glucose (`GLU`), BMI (`BMX`) and blood pressure (`BPX`) are on disk as secondary targets. Reason: the E3 label did not exist in the first download, and HbA1c is a lab value measured in the same participants as the accelerometer (about 4,700 adults in 2011-12 and 4,950 in 2013-14 with both). Consequence: E3 is a population-level association between activity trend and a lab group, with the weak 7-to-30 padding caveat. It is not a diagnostic claim and stays secondary. If E3 results are not usable it is dropped from main results, not replaced with synthetic labels.

### D12. Units and clocks
Per-channel unit tags, WESAD E4 counts converted to g by dividing by 64 (PPG-DaLiA `.pkl` is already in g, checked on data), NHANES MIMS kept as its own unit group, no clock-derived channels without an absolute clock, rectal temperature never used as skin temperature. Reason: pooling unlike units under one robust z-score would hide a dataset shift inside a "channel". Consequence: standardisation is fit per unit group.

### D13. Licences
The work is a paper only, with no product and no commercialisation. Non-commercial terms (WESAD, PPG-DaLiA) are compatible. Obligations: cite every dataset, do not redistribute raw data in this repo (`data/` is ignored), keep attribution for ODC-By and CC BY sets. Reason: all ten core datasets permit research publication. Consequence: any later product use must re-check WESAD and PPG-DaLiA terms.

### D14. Fixed-context windows
E1, E2 and E2act windows all carry the same number of observed bins (E1 48 bins, E2 and E2act 3 bins) and the rest is NaN padding. Reason: variable left padding encodes time since recording start and leaked labels (E2 100 percent, E1 mask-only AUROC 0.71). Consequence: the tensor contracts stay `[120,8]` and `[24,7]`, but effective context is shorter than the nominal 10 h and 2 h. `scripts/mask_control.py` must stay near 0.5 for tasks without informative missingness.

### D15. CCD definition and selection
CCD is a mask-aware TCN plus a selection head g(features, per-channel presence rate). Loss: SelectiveNet selective risk plus a two-sided coverage constraint plus 0.5 times auxiliary cross-entropy. Target selective coverage is picked per seed on validation AURC from {0.5, 0.8, 0.95}. Ranking at test uses the selection logit. Reason: a one-sided penalty saturated the score. Baselines rank by max softmax probability. The first CCD version was run and inspected before this change; that is disclosed in RESULTS.md.

### D16. Framework and scope of this pass
PyTorch on CPU instead of Keras/TFLite, so the TFLite export and latency check from DESIGN section 8 is still open. Nyvra architectures were re-implemented (causal dilated residual TCN, pooling, dropout) without synthetic data, thyroid expert, metabolic formula, scalers or app contracts.
