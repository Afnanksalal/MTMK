# Pre-registration: CCD v2 confirmation study

Frozen in the commit tagged `ccd2-prereg`. At that commit no confirmation dataset has been built, scored or summarised: Georgia and Chapman-Shaoxing/Ningbo (`ecg-arrhythmia`) are only downloaded and checksum-verified; UCDDB is downloaded and only its file format was inspected (signal names, stage-code format). Any change after the tag is listed in "Deviations" at the end of `docs/RESULTS_CCD2.md`, with its reason.

## 1. Background

The pre-specified v1 test failed: CCD v1 (a logistic deferral model fitted on validation subjects) was better than the mask-aware model's own confidence (C) in 1 of 47 Holm-corrected tests, worse in 6 and not different in 40 (`results/primary_family.json`). That result stands and is reported unchanged. The v1 held-out folds have been seen and are development data for v2. v2 was designed from four independent reviews (`docs/research/`) of why v1 failed: too few validation errors to fit coverage weights, and no view of the two faults that break C, values that are stale but marked observed and channel layouts never seen in training.

## 2. Hypothesis

On 12-lead ECG recordings from sites never used for training or design, under lead-I-only input and under stale-as-observed input, CCD v2 has a lower AURC than the max-softmax probability of the mask-aware model C, by at least 0.01.

## 3. Method (implemented in `src/mtmk/ccd2.py` at the tag)

1. Fault-to-mask: per channel, a run of identical consecutive observed values longer than max(0.10, the 99th percentile on clean and quantised training windows) of the channel's observed samples is re-labelled missing.
2. Layout support: channel-presence patterns of training windows, clean and under 4 draws of the training scenarios. Patterns outside that set are unsupported.
3. Test-time masking ensemble: C run 8 times (input, then 7 extra training-scenario masks), probabilities averaged.
4. SIRC score: S1 = max averaged probability; S2 = minus the total-variation distance between zero-fill model A and the ensemble of C; a = mean(S2) - 3 SD(S2), b = 1 / SD(S2), from unlabelled validation windows under 4 draws of the training scenarios; score = -(1 - S1)(1 + exp(-b (S2 - a))).
5. Routing: unsupported windows take A's prediction on the fault-masked input and rank after every supported window.

No parameter is fitted to error labels. No model is retrained: the existing PTB-XL ECG12 models (seeds 0, 1, 2, official folds 1-8 train, 9 validation) and E1 fold models (seed 0) are used as saved.

## 4. Confirmation data

| Set | Role | Units | Label |
|---|---|---|---|
| Georgia, PhysioNet Challenge 2021 v1.0.3 public training slice | primary | recording | normal iff every SNOMED Dx is in {426783006 sinus rhythm, 426177001 sinus bradycardia, 427084000 sinus tachycardia, 427393009 sinus arrhythmia} |
| Chapman-Shaoxing plus Ningbo, PhysioNet `ecg-arrhythmia` 1.0.0 | primary | recording | same rule |
| UCDDB 1.0.0 | secondary (sleep, E1) | 5-min window, grouped by subject | R&K stages mapped as in `adapters/ucddb.py` |

Exclusions fixed in advance: recordings shorter than 10 s or without a diagnosis; PTB and PTB-XL recordings in the Challenge bundle are never read. Signals: 500 Hz to 100 Hz polyphase, first 10 s, mV. Inputs and labels are written to separate files; scoring reads inputs only.

## 5. Scenarios and seeds

Scenario randomness is drawn from `rng_for("ccd2", task, set, scenario, chunk_start)` with 4,096-unit chunks, test-time masks from `rng_for("ccd2-ttme", ...)`, MC dropout from `rng_for("ccd2-mcd", ...)`. Block, stale and held-out fault spans cover 40 percent of each channel's observed extent.

- Primary scenarios: `leadI` (only lead I observed) and `stale` (spans filled with the last observed value and marked observed).
- Secondary scenarios: `full`, `block`, `mix` (50 percent clean, 25 percent block, 12.5 percent stale, 12.5 percent lead I; one regime per recording), `heldout_mix` (50 percent clean, 50 percent split evenly over flatline at zero, clipping to the window's 10th-90th percentiles, stale plus noise at 2 percent of the window SD, a swap of two leads, polarity inversion). The held-out faults were not used to design or fit anything.

## 6. Primary family and decision rule

Four tests: {Georgia, ecg-arrhythmia} x {leadI, stale}. Statistic: AURC(C) - AURC(CCD2), each AURC averaged over the 3 seeds. 95 percent CI and two-sided p from a cluster bootstrap over recordings with 10,000 resamples (seed 8). Holm correction over the four. A test succeeds when Holm p < 0.05 and the gain is at least 0.01. The hypothesis is supported only if all four succeed; partial success is reported as such.

## 7. Secondary analyses (reported, no confirmatory claim)

All scenarios above on both ECG sets and UCDDB; every method: A, C, C-mcd (10 MC dropout passes), C-ens (mean of the 3 seeds), CCD-v1, the ablations C-TTME, C+FM and CCD2-noroute, and CCD2. Metrics: AURC, E-AURC, risk and accuracy at 80 percent coverage, flag rates on clean inputs (false flags), and per-regime deferral in the mixtures. The same analyses on the dev folds of all nine tasks are exploratory.

## 8. Procedure

1. Tag `ccd2-prereg`.
2. `mtmk build-confirm` (labels kept in separate files).
3. `mtmk ccd2-run` (scores; no labels read for confirmation sets).
4. `mtmk ccd2-hash`, commit `results/ccd2/score_hashes.json`.
5. `mtmk ccd2-eval`: join labels, evaluate once, render `docs/RESULTS_CCD2_TABLES.md`.
6. Report every result in `docs/RESULTS_CCD2.md`, including a failure. A redesign prompted by these results would need fresh, untouched data.

## 9. Known limitations, stated in advance

The confirmation labels differ in definition from PTB-XL's superdiagnostic normal class, which lowers accuracy for every method alike. Faults are simulated on real recordings. Three seeds, not five. UCDDB (25 nights) is too small to carry a selective-prediction claim and is secondary.
