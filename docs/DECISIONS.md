# Decision log

This log records historical study and implementation decisions in chronological order. Use the [design](DESIGN.md), [methods](METHODS.md), and [reproduction guide](REPRODUCE.md) for the implemented protocol. D17 supersedes the split proportions in D7, D18 supersedes the method in D15, and D28 records the later addition of credentialed data.

## 2026-12-11

### D1. Public data only
The initial study selected public datasets for reproducibility. The project uses secondary analysis of existing recordings, with no recruitment or device validation study.

### D2. Edge-scale models
Parameter budget under 100k, CPU inference under 10 ms per window, TFLite export checked. Reason: the thesis is lightweight temporal models, and the author's machine is 4 vCPU / 16 GB. Consequence: no transformers, no pretraining at scale.

### D3. Four heads, thyroid removed
Sleep `[120,8]`, state/trend `[24,7]`, drift `[30,1]`, personal trend `[168,6]`. Reason: no public dataset carries thyroid labels with wearable signals, so a thyroid head could only be proven on synthetic labels, which is not publishable. Consequence: the paper is about general temporal trend and change under missingness, not disease-specific detection.

### D4. Method name
Coverage-conditioned deferral (CCD). Project name MTMK. Reason: the contribution is what the model does when coverage drops, not a new backbone.

### D5. Missingness representation
NaN plus boolean mask, fixed channel order, no imputation in the pipeline. Reason: silent imputation is the failure mode the paper studies. Consequence: imputation is an explicit baseline, not a default.

### D6. Standardisation
Robust z-score per channel using train-split median and IQR, fit on train only. Reason: wearable channels have heavy tails and artifacts. The exported implementation uses the fitted median and IQR.

### D7. Splits
Subject-grouped 70/15/15, seed 1337, dataset-stratified, one-window guard band, frozen manifest with hashes. Reason: leakage is the most common fatal flaw in wearable ML. Consequence: no window from one subject appears in two splits.

### D8. Primary datasets
WESAD, PPG-DaLiA, BIDMC, SleepAccel, Sleep-EDF, PTB-XL, CinC 2017, MIT-BIH, NHANES, CAPTURE-24. Reason: all open, no DUA, CPU-feasible. Consequence: DREAMT is an optional upgrade behind a PhysioNet DUA.

### D9. Project separation
Maintain MTMK as a standalone research repository with its own study history.

### D10. Paper first
Output is an arXiv preprint plus a workshop submission, then a journal extension. Reason: solo, no institution, no lab. Consequence: writing and ablation hygiene matter as much as modelling.

### D11. E3 label
NHANES `GHB_G/H` HbA1c (`LBXGH`), adults 18+, binary group at 5.7 percent. Fasting glucose (`GLU`), BMI (`BMX`) and blood pressure (`BPX`) are on disk as secondary targets. Reason: the E3 label did not exist in the first download, and HbA1c is a lab value measured in the same participants as the accelerometer (about 4,700 adults in 2011-12 and 4,950 in 2013-14 with both). Consequence: E3 is a population-level association between activity trend and a lab group, with the weak 7-to-30 padding caveat. It is not a diagnostic claim and stays secondary. If E3 results are not usable it is dropped from main results, not replaced with synthetic labels.

### D12. Units and clocks
Per-channel unit tags, WESAD E4 counts converted to g by dividing by 64 (PPG-DaLiA `.pkl` is already in g, checked on data), NHANES MIMS kept as its own unit group, no clock-derived channels without an absolute clock, rectal temperature never used as skin temperature. Reason: pooling unlike units under one robust z-score would hide a dataset shift inside a "channel". Consequence: standardisation is fit per unit group.

### D13. Licences
The work is a paper only, with no product and no commercialisation. Non-commercial terms (WESAD, PPG-DaLiA) are compatible. Obligations: cite every dataset, do not redistribute raw data in this repo (`data/` is ignored), keep attribution for ODC-By and CC BY sets. Reason: all ten core datasets permit research publication. Consequence: any later product use must re-check WESAD and PPG-DaLiA terms.

### D14. Fixed-context windows
E1, E1eeg, E2, E2act and E2cap windows all carry the same number of observed bins (E1 and E1eeg 24 bins, E2 and E2act 3 bins, E2cap 24 bins) and the rest is NaN padding. Superseded numbers: the first pass used 48 bins for E1. Reason: variable left padding encodes time since recording start and leaked labels (E2 100 percent, E1 mask-only AUROC 0.71). Consequence: the tensor contracts stay `[120,8]` and `[24,7]`, but effective context is shorter than the nominal 10 h and 2 h. The development mask-only control checked whether the padding itself carried label information.

### D15. CCD definition and selection
CCD is a mask-aware TCN plus a selection head g(features, per-channel presence rate). Loss: SelectiveNet selective risk plus a two-sided coverage constraint plus 0.5 times auxiliary cross-entropy. Target selective coverage is picked per seed on validation AURC from {0.5, 0.8, 0.95}. Ranking at test uses the selection logit. Reason: a one-sided penalty saturated the score. Baselines rank by max softmax probability. The first CCD version was run and inspected before this change; that is disclosed in RESULTS.md.

### D16. Framework and scope of this pass
The initial training implementation used PyTorch on CPU with causal dilated residual blocks, pooling, and dropout. The later pipeline added [TFLite export and latency checks](METHODS.md#10-export-exportpy).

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


## 2026-12-12

### D25. New datasets enter as new tasks
DREAMT, Wearanize+, Stress-Predict and LifeSnaps are pooled into new tasks (E1multi, E2multi, E4fit) instead of changing E1, E2 and E4. The CCD v1 Holm family stays the original nine tasks (`primary_family_tasks` in configs/tasks.json; `results/primary_family.json` is unchanged byte for byte). Reason: the v1 and CCD v2 records were computed from the E1/E2 models and must stay reproducible.

### D26. Roles of the new datasets
E1multi trains on PSG-scored wrist data (SleepAccel, HMC, DREAMT, Wearanize+). PSGWatch (accelerometer only) and BIDSleep (Dreem headband labels, multiple nights) are external shift tests. Stress-Predict is pooled into E2multi; it is the only balanced E2 source. LifeSnaps gets its own task, E4fit, with Fitbit units declared as alt units (steps per minute, Fitbit sleep hours, baseline-relative skin temperature). It is not scored against NHANES because the units differ. Noise Holter and CinC 2011 set A are real-fault confirmation sets only. Reason: label quality and unit compatibility decide the role, not dataset size. Details are in the data cards in docs/datasets/.

### D27. Download scope
DREAMT: only `data_64Hz` (about 14 GB). `data_100Hz` (about 93 GB) repeats the E4 channels resampled, alongside PSG channels no head uses. Wearanize+: each PlugNPlay Parquet night is verified against the publisher MANIFEST, reduced to E4, ActivPAL and the score tracks, and deleted, which keeps 0.5 GB of 35 GB. PSGWatch: actigraphy, stage tags and headers, without the 65 GB of raw PSG. Reason: the disk budget, and the rule that only data a head consumes is fetched.

### D28. DREAMT licence
DREAMT is PhysioNet Restricted Health Data 1.5.0. No DREAMT values, rows or per-subject numbers enter the repository, tests, docs or exports; only pooled aggregates are reported. Releasing models trained on DREAMT is not decided and needs the licence holder's terms checked first.

### D29. Wearanize+ labels and signals
The label is ManualScores1, the dataset's stated ground truth. Scorer agreement is reported as label-noise context (Cohen's kappa 0.82 at the 5-min bin). The heart rate (rhr) comes from BVP peaks, not the E4 HR series: on 3 nights with simultaneous PSG ECG, BVP-peak HR had MAE 1.1 bpm and the E4 HR series 2.4 bpm. rmssd and sdnn stay missing: BVP-derived RMSSD correlated with ECG at only r = 0.46. Extractor version 1 missed the PSG score tracks. They are read per night from the parquet `SleepScores` column into `<night>.scores.npz`, and version 2 of the extractor collects them directly.

### D30. Real-fault study of CCD v2
The CCD v2 method and models are reused unchanged on Noise Holter (expert noise grades) and CinC 2011 set A (acceptability grades), pre-registered at tag `ccd2-real-prereg`. The endpoint is the AUROC of the deferral ranking for the faulty grade, against C's max-softmax, with a minimum gain of 0.02 and Holm over 3 tests. All units are primary; units without missing input are a required secondary, because missing values are concentrated in faulty recordings. Score files are hashed and committed before grades are joined, and the evaluator refuses to run on changed files. Result: 1 of 3 tests pass (docs/RESULTS_CCD2_REAL.md).

### D31. Pooling is checked on identical windows
`mtmk pooling` compares base and pooled models on windows matched by content hash in the datasets both tasks share. Reason: pooled headline numbers mix datasets with different class balance, so they cannot show whether pooling helped the original datasets.

### D32. PhysioNet download discipline
PhysioNet drops long transfers, refuses a host with about 40 connections open, and caps throughput at about 330 KB/s per host. Files are fetched by `datasets/fetch_one.sh`, which resumes and never restarts from zero. PhysioNet datasets are queued one after another by `datasets/physionet_queue.sh`.

### D33. Nurse stress dropped
The study excluded the Nurse stress dataset (Dryad). Stress-Predict supplied an approximately balanced stress dataset for E2multi. The E2 label remains a lab-protocol proxy.

### D34. All models exported; E1multi stays local
All 12 tasks are exported to TFLite (`artifacts/export/<task>/`, git-ignored, with `contract.json`). The E1multi model was trained partly on DREAMT. Keep its models and checkpoints local under D28 pending a review of the terms for derived models. The remaining tasks use openly accessible sources, some with research-use restrictions.

## 2026-12-14

### D35. Separate dual-track benchmark

MTMK v2 compares a high-capacity teacher and a distilled edge student against
the frozen v1 baselines. All available seeds within a fold contribute teacher
targets. Single-seed tasks retain their original seed schedule. The v2
pipeline writes to `artifacts/*_v2` and `results/v2`, and the two ECG
confirmation comparisons are retrospective. D28 and D34 govern DREAMT-derived
outputs.

## 2026-12-15

### D36. MoE package follow-up
The grouped-inference follow-up named in REPRODUCE.md becomes one MoE package (docs/MOE.md). Each group gets a tiny gate over frozen V2-Distill experts, so no second model is trained and the edge budget of D2 holds. All groups, including the research tasks E1multi, E2multi, E3 and ECG1, sit in the same package. They share one registry and one CLI (`mtmk moe-train`, `mtmk moe-eval`). D28 and D34 still govern outputs derived from DREAMT.

### D37. Product is the on-device package, not a benchmark
MTMK is the deployable edge pipeline: wearable streams → contract windows and masks → MoE gates → frozen V2-Distill TFLite specialists → predictions (and optional deferral). Study tables and CCD history stay as training/validation evidence; they are not the product identity. The ship set is the shortlist in REPRODUCE.md (sleep E1/E1eeg, state E2/E2act/E2cap, trends E4/E4fit, ECG ECG12). E1multi, E2multi, E3, and ECG1 stay offline research heads under D28/D34. Ingest, deploy-export/predict, and the Android LiteRT host are specified in D38 and docs/DEPLOY.md.

### D38. Deploy bundle format, Android-first host, Health Connect ingest
The product ships as one versioned bundle per fold and seed at `artifacts/deploy/f{fold}_s{seed}/` (git-ignored, like all model binaries under D34). The layout is `manifest.json`, `labels.json`, `gates/` and `experts/<task>/`. Full detail is in [DEPLOY.md](DEPLOY.md).

- **Manifest.** `manifest.json` lists the bundle and contract versions, the ship tasks, the group order and membership, the input order and a SHA-256 for every file. Each specialist keeps its own `contract.json` (shape, slots, units, step or sampling rate, scaler, outputs). A host refuses a bundle whose versions or hashes do not match.
- **Gates.** Each gate is exported twice, as TFLite (the on-device format) and ONNX (a reference for parity checks and non-LiteRT hosts). Gates are a few hundred parameters in total and read only mask-derived features, so they need no value scaling.
- **Specialists.** Experts are the frozen V2-Distill TFLite students from `artifacts/deploy_v2/`, copied unchanged with their `contract.json`. `labels.json` holds class names per task and the regression output names.
- **Android-first.** The first host is an Android app that runs the bundle with LiteRT (the TFLite runtime). iOS and desktop hosts are out of scope until the Android path is validated on a real device.
- **Health Connect ingest.** The app reads wearable data through Android Health Connect and converts it into contract windows and masks on the phone. Raw Health Connect records stay on the device. Unit mismatches against the contract mask the slot out instead of rescaling it silently.
- **Ship set.** E1, E1eeg, E2, E2act, E2cap, E4, E4fit and ECG12, in the groups sleep, state, trends and ecg. All groups are hard-routed. The canonical list is `SHIP_TASKS` in `mtmk.moe.groups`.
- **Research heads excluded.** E1multi, E2multi, E3 and ECG1 are not exported to a bundle. D28 and D34 continue to govern DREAMT-derived models. A research build must opt in explicitly and never writes to `artifacts/deploy/`.
- **Parity gate.** A bundle is valid only if the TFLite experts and gates match their PyTorch references within the tolerances in REPRODUCE.md. The Android runtime must reproduce the Python `deploy-predict` output on the same inputs.

### D39. Int8 PTQ only where the bake-off held; everyone else stays float32
Calibrated int8 PTQ on all 12 V2-Distill exports (fold 0, `mtmk v2-ptq`). Quality held on lab stress (E2), free-living behaviour (E2cap), and HbA1c risk (E3); next-day NHANES trends (E4) drifted softly. Sleep heads, E2act/E2multi, both ECG tasks, and E4fit failed hard. Short QAT on E1/ECG12 did not recover them. Numbers: `results/v2/ptq_int8.json`; write-up: [research/ptq_int8.md](research/ptq_int8.md). **Consequence:** optional int8 PTQ artifacts are kept only for `PTQ_KEEP = E2, E2cap, E3, E4`. All other specialists stay float32 TFLite in the deploy bundle. Do not ship failed-task int8.
