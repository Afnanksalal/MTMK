# Stress-Predict (E2 adapter `stress-predict`)

| At a glance | |
|---|---|
| Used for | E2multi, training |
| Access | Open (GitHub, pinned commit) |
| Licence | MIT |
| Download | `./datasets/download_core.sh stress-predict` (needs `git`) |
| On disk | 0.09 GB |
| Restrictions | Keep the MIT notice; cite both papers named below. Laboratory stress is a protocol label, not a diagnosis. |
| Index | [All data cards](README.md), [sources and access](../../datasets/MANIFEST.md), [audit](../../datasets/AUDIT.md) |

Role: E2multi `train`, pooled with WESAD and the wearable-device stress set (`configs/tasks.json`, D26). The adapter is registered as `stress-predict`; `Time_logs.xlsx` is read with `openpyxl`, declared in `pyproject.toml`.

## Source and licence
- Iqbal T, Simpkin AJ, Roshan D, Glynn N, Killilea J, Walsh J, Molloy G, Ganly S, Ryman H, Coen E, Elahi A, Wijns W, Shahzad A. *Stress Monitoring Using Wearable Sensors: A Pilot Study and Stress-Predict Dataset.* Sensors 22(21):8135, 2022. https://doi.org/10.3390/s22218135
- Repository: https://github.com/italha-d/Stress-Predict-Dataset, commit f49d2eae, cloned to `data/stress-predict`. No checksum file is published.
- Licence: MIT (file `LICENSE`, copyright 2022 Talha Iqbal). It permits use, copying, modification and redistribution with the notice kept, so research use is allowed. The README asks users to cite the Sensors 2022 paper above and Iqbal et al., J. Med. Biol. Eng. 42(2):242-252, 2022 (https://doi.org/10.1007/s40846-022-00700-z).
- Proxy label: laboratory-induced stress is a protocol label, not a clinical or diagnostic state.

## What was used
Used: `Raw_data/Sxx/{ACC,TEMP,IBI}.csv`, `Raw_data/Sxx/tags_Sxx.csv`, `Processed_data/Time_logs.xlsx`.
Not used as input: BVP, EDA and HR (E2 has no slot for them; IBI is the E4's own beat detection), `Improved_All_Combined_hr_rsp_binary.csv` (authors' per-second labels; used only as a test cross-check), `Questionnaires_scores.xlsx`.

## Layout
`Raw_data/S01..S35/` with E4 CSVs (row 1 start unix time UTC, row 2 sample rate; ACC 32 Hz in 1/64 g, TEMP 4 Hz in deg C, IBI = seconds since start and interval in seconds) and `tags_Sxx.csv` (one unix time per button press, with fractions). Parsing reuses `mtmk.io.e4`; windowing is `adapters/e4common.windows`.

## Channel to slot mapping
| Slot | Source | Notes |
|---|---|---|
| rmssd, rhr | IBI.csv | per 5-min bin, `e4common` (cleaned, adjacency-aware) |
| skin_temp | TEMP.csv | minute means, range clip, jump rejection (`e4common`) |
| activity | ACC.csv / 64 g | mean ENMO per minute; `binning.check_g` passes on all 35 subjects. The schema key `wearable_stress_wrist` (divide by 64) is reused, since `info.txt` states the same 1/64 g scale |
| spo2, circadian, sleep_duration | not measured / not recoverable | NaN |

IBI start equals the ACC start in the five subjects inspected (S01, S05, S17, S18, S30); the adapter nevertheless shifts IBI times by `ibi_start - acc_start`.

## Protocol and labels
Protocol order (Time_logs.xlsx columns, README "baseline/relax period in-between each task, for 60 minutes"): consent, baseline/questionnaire (about 10 min), Stroop colour-word test (5-6 min), relax (5), interview (10), relax (5), hyperventilation (2), relax (5), questionnaire (5), relax/baseline (5-10).

| Class | Segments | Source of the choice |
|---|---|---|
| stress (1) | Stroop, interview, hyperventilation | README: "three different stress-inducing tasks". Parallels wesad (TSST = 1) and wearable-stress (Stroop, TMCT, opinions, subtraction = 1) |
| baseline (0) | baseline, the three relax periods, final relax/baseline | wearable-stress counts baseline and rests as 0; wesad counts baseline as 0. The authors' binary label also gives 0 here |
| ignored (-1) | consent, questionnaire, gaps | Questionnaire is a self-report task, not a rest. Gaps between baseline end and Stroop start are unlabelled transitions. The authors label these 0; the E2 label rule needs 4 of 5 minutes so the effect is small, and ignoring is the conservative choice |

Decisions:
- D-SP1: task boundaries come from button-press tags when a tag lies within 240 s of the logged boundary and keeps the order, otherwise from the log. Reason: log times have 1-min resolution and are up to about 150 s off the actual start/end; tags are exact but missing or spurious for some subjects (S01 has 10 tags, S05-S35 have 7, S02-S04 have 9, S17/S18/S30 contain tags with wrong clock values). Tolerances of 90, 120, 150, 180 and 240 s were compared against the authors' labels: 90 s leaves 5 more subjects with differing labels, 120 and 150 s leave S19, 180 and 240 s leave only S06 and S17. 240 s was kept.
- D-SP2: relax periods start and end at the neighbouring task's refined boundary, so no gap opens.
- D-SP3: log clock times have no AM/PM. Hours below 8 are afternoon (sessions ran 09:00-16:30). Time zone is Europe/Dublin (UTC for 7 Feb to 9 Mar 2022).
- D-SP4: minute label needs >= 30 s of one class (as wearable_stress); window label rule from `e4common` (>= 4 of 5 minutes).

Verification against the authors' per-second labels (34 subjects, S02 to S35): on the seconds labelled here, agreement is 100 percent for 32 subjects and above 95 percent for S06 and S17. Differences remain in S06 (the authors used the logged minute marks; a tag 80 s after the logged Stroop end is taken here: 123 s differ) and S17 (82 s differ; its tags carry a wrong clock value). Reading S01: its log lists the baseline after the Stroop task (9:39) and the tags have 10 entries; both are handled (baseline and relax are both class 0). S01 is absent from the authors' processed labels.

## Time base and alignment
All times are unix seconds; recording start is the ACC header. Labels are per second from that start, then per minute. Windows start from minute 15 of the recording, so the first windows cover the consent and baseline period.

## Quality and missingness (measured, 35 subjects)
- Recordings 50 to 59 min (median about 55).
- Windows: 813 (class 0: 415, class 1: 398). Per subject 20 to 29 (median 23); class 0 from 8 to 17, class 1 from 8 to 14. Every subject contributes both classes.
- Hyperventilation (2 min) is too short to carry a window label by itself (needs 4 of 5 minutes); Stroop and the interview supply the class-1 windows.
- Non-NaN share of the three observed bins: rmssd 89.1 percent, rhr 92.3, skin_temp 92.5, activity 100. Windows with rmssd, rhr, skin_temp and activity finite in all three bins: 69.4 percent. Lowest IBI coverage: S28 (35 percent of bins), S17 (42), S22 (56). Temperature mostly missing for S11 (9 percent of bins) and S28 (25); these come from E4 temperature spikes and gaps rejected by `e4common`, not from imputation.
- For comparison under the same E2 windows: wesad 340 windows (205/135, 15 subjects), wearable-stress 540 (502/38, 35 subjects).
- Windows overlap (5-min bins, 1-min stride), so the number of independent examples is about 4 to 5 per subject per class.

## Open points
- The log has no AM/PM and no time zone; D-SP3 is inferred and cross-checked against tags (tag times fall in the same 09:00-16:30 range).
- Questionnaire minutes could alternatively be class 0 (authors' choice). A different choice changes the number of class-0 windows only slightly.
