# BIDSleep (Apple Watch + Dreem headband) -> E1

Adapter: `src/mtmk/adapters/bidsleep.py`. Dataset name `bidsleep`, root `data/bidsleep`.

## Status of this card

**The download is pending.** PhysioNet caps throughput per host (D32), so all 253 nights are still being fetched through `datasets/physionet_queue.sh`. `data/bidsleep` does not exist yet and `mtmk check-data` fails for it until the checksums pass. E1multi's external test on BIDSleep has not been run and no number exists.

When this card was written physionet.org was unreachable from the build host, so the README and licence page were not read. Items marked **UNVERIFIED** come from the authors' public code or the paper abstract.
Full-set coverage numbers are **not measured yet**; a script to produce them is at the end.
Measured so far: 1 complete night (Bidslab00/7: HR, labels, and the first ~25% of motion) plus the
labels of Bidslab00/3 and Bidslab00/6.

## Source

- PhysioNet, BIDSleep Apple Watch Dataset, version 1.0.1. https://physionet.org/content/bidsleep-dataset/1.0.1/
- Paper: Song T-A, Zhang Y, Zhou Z, Hou L, Malekzadeh M, Behzad A, Dutta J. AI-driven sleep staging
  using instantaneous heart rate and accelerometry: insights from an Apple Watch study. IEEE Trans.
  Biomed. Eng., 2025. https://doi.org/10.1109/TBME.2025.3612158 (the authors ask that the dataset and code be cited via this paper).
- Licence: PhysioNet open access, `LICENSE.txt` ships with the data (**UNVERIFIED**: text not read).
- Participants: 47 healthy adults, 3-7 nights each (253 nights in the file list), Apple Watch Series 6
  worn on the wrist and a Dreem 2 headband.

## To be downloaded

All 253 nights x {`hr.csv`, `labels.mat`, `motion.csv`} plus `README.md`, `LICENSE.txt` and
`SHA256SUMS.txt` (761 files in the download list). Nothing skipped.

## Layout

`BidslabXX/<night>/` with `motion.csv` (header `Timestamp,x,y,z`, unix seconds, acceleration in g),
`hr.csv` (no header: unix seconds, bpm), `labels.mat` (MATLAB v5: `dreem_label`, `expert_label`,
`recStart`; each label array is 1 x N uint8).

## Channel to slot mapping (task E1, step 300 s)

| Slot | Source | Rule |
|---|---|---|
| rhr | `hr.csv` | mean bpm per 5-min bin; readings outside 30-220 bpm dropped; bin needs >= 10 readings (`HR_MIN_PER_BIN`); then `clip_to_range` (30-200) |
| activity | `motion.csv` | mean ENMO = max(‖a‖ - 1, 0) in g; bin needs >= 7500 samples (`ACC_MIN_PER_BIN`, half of 5 min at 50 Hz) |
| movement_var | `motion.csv` | variance of ‖a‖ in g^2, same count rule |
| tod_sin | clock | sin(2*pi*h/24) with h the local America/New_York hour at the bin centre, DST resolved with `zoneinfo` |
| rmssd, sdnn, skin_temp, resp_proxy | none | NaN: the watch export has no beat intervals, temperature or respiration |

`binning.check_g` asserts the median ‖a‖ is plausible for g (rejects m/s^2 exports).
HR cadence was measured on Bidslab00/7: median spacing 5.0 s, maximum 25 s, no gap above 60 s, 3471
readings over 5.5 h, range 50-102 bpm. The ~0.2 Hz rate gives about 60 readings per 5-min bin, so
10 is a sixth of a full bin, the same ratio sleepaccel uses (10 of ~60). Accelerometer cadence is
50 Hz (median sample spacing 0.02 s on the file head; the constant is named `ACC_FS`).

## Labels

- Source: `dreem_label`, the Dreem 2 headband's EEG-based scoring (**not polysomnography**). The
  authors report 71% four-class accuracy for their own model against it, which indicates a weaker
  reference than PSG. `expert_label` is also in the file; epoch agreement with `dreem_label` was
  0.87, 0.81 and 0.87 on the three nights read. Its provenance is not documented anywhere I could
  read, so it is not used.
- Epoch: 30 s, epoch i covers `recStart + 30*i` to `+30*(i+1)`. Evidence on Bidslab00/7: 665 epochs
  = 5.54 h; HR starts 249 s before epoch 0 and ends 52 s before the end of the last epoch, so the
  recording spans the label range.
- Codes (**UNVERIFIED**, from the authors' SLAMSS-IFS notebooks, and consistent with hypnogram
  structure: code 3 early in the night, 4 in late-night blocks): 0 wake, 1 N1, 2 N2, 3 N3, 4 REM,
  5 unscored. Mapped to 0 wake, 1 light (1, 2), 2 deep (3), 3 REM (4); 5 -> -1.
  Code 5 appeared once in the three nights read (the last epoch of Bidslab00/6).
- 5-min bin label: class holding >= 6 of its 10 epochs, else -1 (shared `sleepcommon.bin_labels`).
- `recStart` is a naive wall-clock string; it is read as America/New_York. Check: `recStart` for
  Bidslab00/7 is 23:34:23, the first HR reading is 23:30:14 EST in that zone, consistent with the
  watch being started shortly before the headband. A wrong zone would shift it by hours.

## Subject and record

Subject = person (`BidslabXX`), the unit of cross-validation splitting. Record = `"<subject>/<night>"`.
Nights are read in numeric order. A night folder missing any of the three files is ignored.

## Nights excluded

`long_enough`: at least 4 h of scored epochs (shared constant `MIN_NIGHT_H`). The three nights read
all pass (Bidslab00/7: 665 scored epochs, 5.5 h; Bidslab00/6: 885, 7.4 h; Bidslab00/3: 993, 8.3 h).
Number excluded over the full set: **not measured yet**.

## Natural missingness

Wear gaps are left as NaN, never filled. A bin is NaN for a channel when it holds fewer samples than
the count rule above. Windows with no finite value in the context are dropped by `fixed_context`.
Full-set values still to be measured with the script below: coverage per slot over scored bins,
number of bins where both HR and motion are missing, nights below 4 h, windows per class.
On Bidslab00/7, HR coverage of scored bins was 100% (62 of 62 labeled bins; no gap longer than 25 s).

## Decisions

- Bins are anchored on `recStart` so bins and epochs line up exactly (10 epochs per bin); signals
  before `recStart` or after the last epoch are not used, since there is no label for them.
- rmssd/sdnn stay NaN. Instantaneous HR at ~0.2 Hz cannot give beat-to-beat intervals, and deriving a
  pseudo-HRV from it would not be the quantity the slot names.
- No imputation of any kind.
- No h5py path: the three `labels.mat` files read are MATLAB v5 and `loadmat` raises on v7.3, so a
  different format would fail at once rather than be misread.
- Role: `external` for E1multi (`configs/tasks.json`). The reference is EEG-based but not PSG, the watch generation and
  population differ from sleepaccel, and it contains 253 nights from 47 persons, which suits a
  multi-night shift test. Training on it is possible but would mix a weaker label source into the
  PSG-labelled training pool.

## Full-set coverage script

```python
from mtmk import config
from mtmk.adapters import bidsleep as b

t = config.load("E1")
for s in b.subjects():
    for n in b.nights(s):
        print(s, n, b.night_report(t, s, n))
```
