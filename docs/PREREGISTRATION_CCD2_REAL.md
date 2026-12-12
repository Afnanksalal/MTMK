# Pre-registration: CCD v2 on real sensor faults

Frozen at git tag `ccd2-real-prereg`. Everything below (code, settings in `configs/tasks.json` key `ccd2_real`, decision rule) is fixed by that tag. Any later change is logged in section 10 with its reason.

## 1. Background

CCD v2 (`docs/PREREGISTRATION_CCD2.md`, tag `ccd2-prereg`) passed 3 of its 4 pre-registered tests on Georgia and Chapman/Ningbo 12-lead ECG (`docs/RESULTS_CCD2.md`). All of those faults were simulated (lead-I-only input, stale values). This study asks whether the same method, unchanged, defers recordings that people graded as faulty. No model is retrained and no CCD v2 component is changed: the models are the ECG1 and ECG12 models of the main study and CCD v2 is fitted exactly as in `ccd2_run.py` (same training data, same seed per job).

## 2. Hypothesis

On two independent sets of ECG recordings with human quality grades, the CCD v2 deferral ranking separates faulty from clean recordings better than the max-softmax confidence of the mask-aware model C, by at least 0.02 AUROC.

## 3. Data (never used for training, design or fitting)

| Set | Head | Unit | Grade | Cluster |
|---|---|---|---|---|
| Noise Holter Database 1.0.0 (PhysioNet) | ECG1 (single lead, 9 s windows at 100 Hz, record-level averaging) | record = one lead of one segment | expert class Clean / N1 / N2 from the header | patient |
| PhysioNet/CinC Challenge 2011 set A | ECG12 (10 s, 100 Hz, 12 leads) | recording | graders' RECORDS-acceptable / RECORDS-unacceptable | recording (no person id) |

Fixed in advance:
- Noise Holter: the 6,130 segments present on disk (the 125 listed in RECORDS but not distributed are absent; they are patients 233 to 240). Each lead of a segment is its own record, cut into non-overlapping 9 s windows; the remainder is dropped and nothing is padded. Signals are resampled 200 Hz to 100 Hz and passed through the schema's ±10 mV range rule (out-of-range samples become missing).
- CinC 2011: the 998 set A recordings that appear in exactly one grade list; the 2 recordings in neither list are excluded. Set B has no public grades and is never read. Signals 500 Hz to 100 Hz, mV, the same range rule, flat leads kept as recorded.
- Adapters: `src/mtmk/adapters/noise_holter.py`, `src/mtmk/adapters/cinc2011.py` at the tag. Inputs and grades are written to separate files by `mtmk ccd2-real-build`.

Known before freezing (from the inputs and the grade lists only, no model output; see `docs/datasets/noise-holter.md` and `docs/datasets/cinc2011.md`):
- Noise Holter: 21,008 windows from 197 patients (13,571 Clean, 3,403 N1, 4,034 N2). 22 percent of N2 windows and about 1 percent of N1 windows contain out-of-range samples (missing after the range rule); no Clean window does. Constant runs from the device's coarse quantisation are more common in Clean windows than in noisy ones.
- CinC 2011: 773 acceptable and 225 unacceptable recordings. 76 percent of unacceptable and 8 percent of acceptable recordings contain missing values after the range rule; 34 percent of unacceptable and 0.1 percent of acceptable recordings have at least one flat lead.

## 4. Scoring

Scenario `full` only: the recorded input, no simulated fault. Every saved model pair scores the inputs (`mtmk ccd2-real-run`): ECG1 has 5 cross-validation fold models (seed 0), ECG12 one hold-out model per seed (seeds 0, 1, 2). Methods, all as implemented at `ccd2-prereg`: A, C, C-mcd (10 MC dropout passes), CCD-v1, C-TTME, C+FM, CCD2-noroute, CCD2, plus the fault and unsupported-layout flags. Score files are hashed (`mtmk ccd2-real-hash`) before any grade is read; the evaluation refuses to run if a score file no longer matches its hash.

## 5. Endpoint

For a contrast (a faulty grade against the clean grade), the AUROC of the deferral ranking (minus each method's confidence score) with the faulty grade as the positive class. Per seed, the scores of that seed's fold models are averaged (as in the CCD v2 study); windows are averaged into records for ECG1; AUROC is computed per seed and averaged over seeds.

## 6. Primary family and decision rule

Three tests, all on every unit of the contrast (`all`):
1. Noise Holter, N2 vs Clean.
2. Noise Holter, N1 vs Clean.
3. CinC 2011 set A, unacceptable vs acceptable.

Statistic: AUROC(CCD2) - AUROC(C). 95 percent CI and two-sided p from a cluster bootstrap (clusters in section 3) with 10,000 resamples, seed 8. Holm correction over the three. A test succeeds when Holm p < 0.05 and the gain is at least 0.02. The hypothesis is supported only if all three succeed; partial success is reported as such.

## 7. Secondary analyses (reported, no confirmatory claim)

- The same contrasts restricted to units with no missing input value (`complete`). Because missing values occur far more often in faulty recordings (section 3), a gain seen only in `all` means the advantage comes from how the method handles missing values, not from detecting faults in observed values. Both are reported side by side.
- Every method's AUROC and its gain over C with CIs; reference rankers: the share of missing input values, and for ECG1 the probability C gives to its own `noisy` class (ECG1 was trained with a noisy class on CinC 2017).
- Fault-mask and unsupported-layout flag rates by grade, including the false-flag rate on clean recordings.

## 8. Procedure

1. Tag `ccd2-real-prereg`.
2. `mtmk ccd2-real-build` (grades written to separate files).
3. `mtmk ccd2-real-run` (no grades read).
4. `mtmk ccd2-real-hash`, commit the hash file.
5. `mtmk ccd2-real-eval` (verifies hashes, joins grades, writes `results/ccd2_real/` and `docs/RESULTS_CCD2_REAL_TABLES.md`).
6. Write `docs/RESULTS_CCD2_REAL.md` with the result as it is, including failures.

## 9. Known limitations, stated in advance

- Grades are single human judgements; Noise Holter does not state its annotator count or agreement.
- No diagnosis labels exist for either set, so this study cannot measure selective-classification risk (AURC). It measures whether deferral tracks recorded fault grades.
- Noise Holter leads and device are unnamed; CinC 2011 recordings come from mobile-phone acquisition of volunteers and have no person id, so recordings are treated as independent.
- The ECG1 head was trained with a `noisy` class, which gives C a strong built-in fault signal on Noise Holter; the comparator is still C's max-softmax, as pre-registered for CCD v2.

## 10. Deviations

None at the tag.
