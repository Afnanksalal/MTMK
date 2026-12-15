# Noise Holter Database 1.0.0 (`noise-holter`)

| At a glance | |
|---|---|
| Used for | ECG1, CCD v2 real-fault confirmation (never trained on) |
| Access | Open (PhysioNet, no account) |
| Licence | ODC-By 1.0 |
| Download | `./datasets/download_core.sh noise-holter` |
| On disk | 0.18 GB |
| Restrictions | Attribution (citation below). |
| Index | [All data cards](README.md), [sources and access](../../datasets/MANIFEST.md), [audit](../../datasets/AUDIT.md) |

Role: **confirmation** for the CCD v2 real-fault study, head **ECG1**. Not used for training.

## Source

- PhysioNet, https://physionet.org/content/noise-holter-database/1.0.0/ (the page itself was unreachable from this machine while the card was written; everything below comes from the downloaded `README.md`, `LICENSE.txt`, `RECORDS`, `ANNOTATORS`, `SHA256SUMS.txt` and the WFDB files).
- Citation: Fleury Q, Dubois R, Christophle-Boulard S, Extramiana F, Maison-Blanche P (2026). Noise Holter Database: a multi-device, multi-arrhythmia real-world clinical ECG signal quality benchmark (version 1.0.0). PhysioNet. https://doi.org/10.13026/8kac-hn03
- Licence: Open Data Commons Attribution License v1.0 (ODC-By, `LICENSE.txt`). Attribution is the only condition. No restricted-data rules apply.
- Integrity: `SHA256SUMS.txt` published with the dataset, verified 24524/24524 files (`data/STATUS.txt`).

## What was downloaded

`data/noise-holter/`: `README.md`, `LICENSE.txt`, `RECORDS`, `ANNOTATORS`, `SHA256SUMS.txt`, `wfdb_files/` with 6130 segments x 4 files (`.dat`, `.hea`, `.atr`, `.qrs`). Nothing was skipped.

Discrepancy to be aware of: `RECORDS` and the README list **6255** segments (README: 258 patients); the distribution holds **6130** (125 listed segments absent, all from patients 233-240, and the published `SHA256SUMS.txt` has no entry for them). File name prefixes give 310 patient numbers (316 in `RECORDS`), so the README's 258 does not match the file names either. The adapter uses what is on disk and treats the prefix as the patient. Patient numbers are assumed to identify people; the dataset does not say so beyond the README ("258 two-lead recordings from distinct subjects"). Open question: whether the missing 125 segments are a PhysioNet-side omission or a download problem (the checksum file suggests the former).

## Content (from README and headers)

- Ambulatory Holter ECG, **200 Hz** in all 6130 headers (README says 200 or 256 Hz; no 256 Hz segment is present), 16-bit, physical unit mV.
- Segments of 4 s to 349 s (5th/50th/95th percentile 5/10/88 s), 34.9 h in total.
- 3641 segments hold two channels (`A`, `B`), 2489 hold one (1300 `A`, 1189 `B`). A segment holds two channels only when both share the same quality class and events. Lead identity (which limb or precordial pair) is not documented. The README says the header names the Holter device; none of the headers does (each has one comment line only), so the device is unknown.
- Header comment, one per segment: `CLASS:<Clean|N1|N2> | NOISE:<type> | EVENTS:<e1 | e2 ...>` (events are themselves `|`-separated, up to five).
- Quality classes (README): **Clean** (waves readable), **N1** (noisy but QRS reliably identifiable), **N2** (severe, atrial and ventricular activity obscured). Noise types found: None, Baseline Wander, Mid Frequency, High Frequency, Electromagnetic Noise, Motion Artifact, 50 Hz Power Line Interference.
- Events found: SVPB, VPB, A. Fib., AVB, A. Flutter, SV Couplet, V Couplet, Brady, TachySV, TachyA, TgSV, MB. They are segment-level pathology flags, not a rhythm class per beat.
- `.atr` has beat symbols with rhythm context in `aux_note`; `.qrs` is detector output. Neither is read by the adapter.
- **Annotator structure**: the README does not say how many annotators graded the segments or whether any segment was double-read. `ANNOTATORS` only lists annotation file types (`atr`, `qrs`). Treat the grades as single, unadjudicated expert labels; no inter-rater agreement can be computed.

## Mapping to the ECG1 contract

Contract: 900 steps at 100 Hz (9 s), one channel `lead_I_like`, mV.

| Step | Rule | Reason |
|---|---|---|
| Unit | each lead of each segment is a separate recording (`record = <segment>:<lead>`), subject = patient number | ECG1 is single-lead; a label applies to one lead |
| Resample | 200 Hz to 100 Hz, polyphase (`resample_poly`, gcd rule as `challenge12.py`) | same as ECG12/ECG1 pipelines |
| Windows | non-overlapping 9 s windows from the segment start, remainder dropped, no padding | padding or a right-aligned tail would let segment length leak through the mask (rule used by `cinc2017.py`); the 10 s segments yield one window |
| Short segments | segments under 9 s yield no window | 1.5 s of NaN padding would be a fault we introduced |
| Range | `schema.clip_to_range("ecg")`: samples beyond +-10 mV become NaN | project rule; see "Real faults" for what it does here |
| Gain | physical mV from the header gain (`wfdb.rdsamp`) | the digital values of every segment are rescaled to the full int16 range, so only the header gain carries amplitude |

Cardinality on the real data: 9771 lead-segments, 6527 of which yield at least one window, **21008 windows** from 6527 recordings and 197 patients (patients with no segment of 9 s or longer are absent).

## Labels (stored apart from the inputs)

`build_confirmation` writes `y` to `confirm_ECG1_noise-holter.labels.npz`, the inputs to `confirm_ECG1_noise-holter.npz`. `y` is an int64 vector per window, columns in `noise_holter.LABEL_COLUMNS`:

| Column | Values |
|---|---|
| `quality` | 0 Clean, 1 N1, 2 N2 |
| `noise_type` | 0 None, 1 Baseline Wander, 2 Mid Frequency, 3 High Frequency, 4 Electromagnetic Noise, 5 Motion Artifact, 6 50 Hz Power Line Interference |
| `lead` | 0 channel A, 1 channel B |
| `n_leads` | 1 or 2 channels in the source segment |
| `af` | 1 if `A. Fib.` is among the segment's events |
| `any_event` | 1 if the events field is not `None` |

All windows of a segment inherit its label. These are not ECG1 rhythm classes: the dataset has no normal / AF / other / noisy ground truth for ECG1.

## Real faults, measured on the adapter output (all 21008 windows)

| | Clean | N1 | N2 |
|---|---|---|---|
| Lead-segments (all) | 4429 | 3239 | 2103 |
| Windows | 13571 | 3403 | 4034 |
| Recordings with a window | 3498 | 1740 | 1289 |
| Patients with a window | 193 | 121 | 106 |
| Median SD (mV) | 0.18 | 0.46 | 0.97 |
| Windows with any NaN (over-range samples) | 0 | 46 | 884 (21.9%) |
| Windows with more than 10% NaN | 0 | 3 | 367 |
| Mean flat-run fraction (runs of at least 10 identical samples at 100 Hz) | 0.014 | 0.000 | 0.0005 |
| Windows with more than 10% in flat runs | 702 | 0 | 6 |
| Windows with the `af` flag | 2156 | 487 | 138 |

Noise type by class (windows): Clean: None 13568, High Frequency 3. N1: Mid Frequency 1954, High Frequency 998, Baseline Wander 275, None 130, Electromagnetic 46. N2: Mid Frequency 3121, High Frequency 879, Motion Artifact 22, Baseline Wander 10, 50 Hz 2. 139 patients have both clean and noisy windows, 54 have clean windows only, 4 have no clean window. Lead A 10447 windows, lead B 10561. 914 windows come from single-lead segments.

What the faults look like:

- **Noise is mostly additive**: mid and high frequency (93% of noisy windows) and baseline wander. Stuck-at, flatline and missing-lead faults are essentially absent from N1 and N2 (N2: 6 windows with more than 10% flat runs).
- **Flat runs occur in Clean data, not in noisy data.** The device quantisation is coarse relative to the signal: 702 Clean windows (5.2%) have more than 10% of samples in runs of 10 or more identical values after resampling, against 0 of N1. A fault detector keyed on constant runs will flag clean windows here and miss the noisy ones.
- **Digital saturation is not observable.** Every segment is rescaled so its minimum and maximum sit at about -32767 and +32766, so counting samples at the ADC limit says nothing about the recording.
- **Over-range samples**: in N2, 308 of 2103 lead-segments (before windowing) have samples beyond +-10 mV; the adapter turns them into NaN, so the mask of an N2 window is partly informative about its label (884 windows, 21.9%, against 0 Clean). Any analysis must report windows without NaN separately.

## Decisions

- ECG1, not ECG12: two unnamed channels cannot fill 12 named leads, and zero-filling the rest is forbidden.
- Both leads of a two-lead segment become two records. Their labels are identical by construction; analyses must cluster by patient, not by record.
- Window start at the segment start, remainder dropped (not right-aligned): keeps windows disjoint and avoids duplicate content.
- `y` is a vector so the lead, noise type and events travel with the label; `build_confirmation` stores the whole vector, and the real-fault evaluator (`src/mtmk/ccd2_real.py`) reads the quality grade from column 0 (`grade_column` in `configs/tasks.json`, key `ccd2_real`).
- Events kept as flags only; the `.atr` beat annotations are unused.

## Known quality issues

125 listed segments absent (above); patient count mismatch (258 stated, 310 prefixes on disk); no annotator information; Clean segments are longer (median 20 s) than N1 and N2 (9 s and 10 s), so Clean windows come from fewer, longer segments; 54 of 197 patients contribute Clean windows only.
