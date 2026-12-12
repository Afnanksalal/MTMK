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
E1, E1eeg, E2, E2act and E2cap windows all carry the same number of observed bins (E1 and E1eeg 24 bins, E2 and E2act 3 bins, E2cap 24 bins) and the rest is NaN padding. Superseded numbers: the first pass used 48 bins for E1. Reason: variable left padding encodes time since recording start and leaked labels (E2 100 percent, E1 mask-only AUROC 0.71). Consequence: the tensor contracts stay `[120,8]` and `[24,7]`, but effective context is shorter than the nominal 10 h and 2 h. `scripts/mask_control.py` must stay near 0.5 for tasks without informative missingness.

### D15. CCD definition and selection
CCD is a mask-aware TCN plus a selection head g(features, per-channel presence rate). Loss: SelectiveNet selective risk plus a two-sided coverage constraint plus 0.5 times auxiliary cross-entropy. Target selective coverage is picked per seed on validation AURC from {0.5, 0.8, 0.95}. Ranking at test uses the selection logit. Reason: a one-sided penalty saturated the score. Baselines rank by max softmax probability. The first CCD version was run and inspected before this change; that is disclosed in RESULTS.md.

### D16. Framework and scope of this pass
PyTorch on CPU instead of Keras/TFLite, so the TFLite export and latency check from DESIGN section 8 is still open. Nyvra architectures were re-implemented (causal dilated residual TCN, pooling, dropout) without synthetic data, thyroid expert, metabolic formula, scalers or app contracts.

### D17. Larger datasets instead of small-sample results
HMC (151 PSG nights with ECG) joins SleepAccel for E1; the PhysioNet wearable-device stress dataset (35 E4 subjects) joins WESAD for E2; CAPTURE-24 (151) becomes its own activity-state task (E2cap); Sleep-EDF becomes the EEG variant E1eeg with telemetry as an external set; PTB-XL and CinC 2017 become the lead-dropout and single-lead tasks; MIT-BIH and BIDMC validate the signal pipeline. Reason: the first pass had 2 to 4 test subjects per task, too few to rank methods. Consequence: every task is evaluated by 5-fold subject cross-validation (PTB-XL: official folds) with subject-level bootstrap CIs.

### D18. CCD redesign, fixed before scoring
CCD is a logistic model of P(correct) from the mask-aware model's output (max probability, margin, entropy) and the input's coverage (per-channel observed fraction, fraction of channels present), fitted on validation subjects under drawn training scenarios. The first-pass SelectiveNet head is kept as the baseline CCD-SN. Reason: the SelectiveNet head saturated in the first pass and is costly to train. The specification was frozen before the test folds were scored.

### D19. Compute budget
Single-thread workers, crop to the fixed context, strided stems for ECG (8) and E4 (4), one random segment per record per epoch for CinC, 3 seeds only where data are small (E2, E2act) or the split is fixed (PTB-XL), MC dropout as the ensemble-style baseline everywhere and deep ensembles where 3 seeds exist. Reason: 4 vCPU shared with other jobs. Consequence: seed variance is reported only for the 3-seed tasks; fold-to-fold variation and the subject bootstrap carry the uncertainty elsewhere.

### D20. Signal-pipeline rules validated on reference data
R-peak threshold fraction 0.15 (chosen on MIT-BIH by F1; MIT-BIH numbers are in-sample), HR as 60 / median in-range IBI (BIDMC ECG-PPG MAE 0.47 bpm, against 1.85 with the mean), RMSSD/SDNN only when at least 80 percent of in-range IBIs pass the ectopic filter (clinical HMC nights contain arrhythmia), adjacency-aware successive differences. Reason: each rule was checked against annotations or an independent sensor before use.

### D21. Earlier results withdrawn
The first-pass E2 results used E4 inter-beat intervals timed from the E4 session start while the WESAD and PPG-DaLiA labels follow the pickle's crop, 82 s to 26 min later. All first-pass results are replaced by this pipeline.

### D22. CCD v2 as a pre-registered confirmation study
After v1 failed its primary test, four independent reviews (docs/research/) diagnosed the failure and the protocol. v2 (fault-to-mask, layout support, test-time masking ensemble, SIRC score, routing to the zero-fill model) fits nothing to error labels. It was frozen in commit 9317ad9 (tag ccd2-prereg) before any confirmation data were built or scored. Reason: a redesign after seeing the test folds is only credible on untouched data with a frozen specification. Consequence: v1's 1 / 6 / 40 stays the reported v1 result; the v1 test folds are development data for v2.

### D23. Confirmation data
Georgia (Challenge 2021 public training slice) and Chapman-Shaoxing plus Ningbo (ecg-arrhythmia 1.0.0) are the primary sites; UCDDB is secondary; the MIT-BIH Polysomnographic Database is downloaded but not an endpoint. Labels (sinus rhythm statements only = normal) and exclusions were fixed before any summary. Inputs and labels are stored apart and score files are hashed before labels are joined. Reason: blind, auditable confirmation.

### D24. Frozen code is the specification
Computational speed-ups that would change random-draw order are not applied after the freeze, even if statistically equivalent. Bug fixes are allowed and are listed as deviations with their effect. Reason: verifiability of the pre-registered pipeline.

