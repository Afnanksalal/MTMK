# More sleep data for E1: wearables recorded alongside PSG

> Update 2026-12-13: this is the survey as written; current status is in [`DATA_PLAN.md`](DATA_PLAN.md). Wearanize+ OA, BIDSleep, PSGWatch and DREAMT were adopted (data cards in [`docs/datasets/`](../datasets/)). Wearanize+ OA gave 92 usable E4 nights, not the 98 estimated below from the manifest. AAUWSS and Newcastle are Tier 2 and not started.

Searched and checked on 2026-12-12. Nothing was downloaded.

**VERIFIED** means I fetched the landing page or the repository API myself and read the licence, the access rule and the file list there. **UNVERIFIED** means I only have search results or a secondary listing.

E1 slots used for the "fills" column: rhr, rmssd, sdnn, activity, movement variance (mvar), skin temperature (temp), respiration (resp), time of day (tod). We already have SleepAccel, HMC, Sleep-EDF, UCDDB, slpdb and MIT-BIH.

## Short answer

Five open datasets put a wrist device next to a sleep reference and can be downloaded today without a DUA:

1. **Wearanize+ OA**: Empatica E4 plus PSG, about 98 usable nights, CC BY 4.0. This is the best fit. It is the same E4 we already parse in `adapters/e4common.py`, and it fills every E1 slot except SpO2.
2. **BIDSleep**: Apple Watch heart rate and acceleration, 47 people and 253 nights, ODC-By. It is the same device family as SleepAccel and has wall-clock time. The labels come from a Dreem 2 headband, not PSG.
3. **AAUWSS**: E4 plus PSG with ECG, 13 people, CC BY 4.0. It is small but has the full channel set.
4. **PSGWatch**: GENEActiv on both wrists plus PSG with ECG, 43 people (37 scored), CC BY 4.0.
5. **Newcastle PSG + GENEActiv**: both wrists, 28 sleep-clinic patients, CC BY 4.0. It has no heart data.

Two more are open but weaker for E1. **EESM19** has GENEActiv with home partial PSG. **BOAS** has a forehead headband with PPG and an IMU, plus PSG pulse and SpO2.

**DREAMT** is the strongest dataset behind a DUA (100 sleep-clinic patients, E4 plus full PSG). Getting it needs only a free PhysioNet account and an online DUA signature. There is no credentialing and no institutional sign-off.

## 1. Open, no DUA: wearable or wrist device with a sleep reference

| # | Dataset | Status | Device and channels | Reference | Subjects / nights | Size, format | Licence and access | E1 slots it fills |
|---|---|---|---|---|---|---|---|---|
| 1 | Wearanize+ OA | VERIFIED | Empatica E4 (left wrist): BVP 64 Hz, ACC 32 Hz (1/64 g), EDA 4 Hz, TEMP 4 Hz, HR 1 Hz; raw E4 zips also hold the standard IBI export. Also a Zmax headband (EEG, ACC 256 Hz, PPG) and an ActivPAL thigh patch (ACC 20 Hz) | Home PSG (SOMNOscreen plus), AASM, two manual scorers plus U-Sleep v2.0 | 130 healthy adults aged 18-39, one night each. 121 have E4 zips, 103 have manual scores, **98 have both** (counted from MANIFEST.txt) | 139 GB in total. The E4 zips are about 20 MB each (about 2.5 GB for all). PlugNPlay EDF/Parquet (37 GB) holds 100 subjects. SHA-256 in MANIFEST.txt | **CC BY 4.0**, open WebDAV download. Research use only, and you must not try to re-identify participants | rhr, rmssd, sdnn (IBI), activity, mvar, temp, resp (PPG-derived), tod (E4 files carry Unix time; check this after download) |
| 2 | BIDSleep (PhysioNet `bidsleep-dataset` v1.0.1) | VERIFIED | Apple Watch through a custom watchOS app: instantaneous HR (about 0.2 Hz, bpm) and 3-axis acceleration, both with Unix timestamps | **Dreem 2 EEG headband** at home. Auto-staged, then corrected epoch by epoch by one expert. Both label sets are provided (W, N1, N2, N3, REM, unknown) | 47 healthy adults, 3-7 nights each, **253 nights** | 27.9 GB, CSV plus `labels.mat` | **ODC-By 1.0**, open | rhr, activity, mvar, tod (`recStart` is in US Eastern time). HR is too sparse for rmssd/sdnn. No temp or SpO2 |
| 3 | AAUWSS (Zenodo 16919071) | VERIFIED | Empatica E4: BVP, IBI, HR, ACC, EDA, TEMP. PSG ECG 200 Hz | In-lab PSG (EEG, EOG, EMG, ECG) at Aarhus University Hospital, AASM, one scorer | 13 people without diagnosed sleep problems, 1 night each. Subjects 12 and 13 have PSG gaps | 6.6 GB zip: E4 CSVs, EDF, XLSX hypnograms, plus aligned 30 s pickles | **CC BY 4.0**, open | all except SpO2. ECG gives a reference for rmssd |
| 4 | PSGWatch (University of Warsaw Dataverse, doi:10.58132/DCQYO1) | VERIFIED | GENEActiv Original on **both wrists** (3-axis acceleration, plus the device's temperature and light sensors). PSG with **EKG**, EMG, EOG and 21 EEG channels at 500 Hz | Lab PSG, AASM, one expert | 43 people. **37 nights scored** (6 too noisy) | 66 GB. OpenBCI `.raw`/`.xml`/`.tag` (read with the `readmanager` PyPI package); actigraphy.zip is 0.98 GB | **CC BY 4.0** (from the dataset's schema.org metadata), open | rhr, rmssd, sdnn (from PSG ECG, as with HMC), activity, mvar, temp (device temperature, affected by bedding), tod (probably in the XML; check it) |
| 5 | Newcastle PSG + accelerometer (Zenodo 1160410) | VERIFIED | GENEActiv on both wrists at 85.7 Hz, `.bin` (read with the R package GENEAread). The files also hold device temperature and light | Clinic PSG, 30 s stages. No other PSG signals were kept | 28 sleep-clinic patients (diagnoses listed in a CSV). 55 wrist files (P10's right wrist is missing) | 963 MB zip | **CC BY 4.0**, open. The record warns that participant IDs inside the file headers are wrong; use the file names instead | activity, mvar, temp, tod. **No heart rate** |
| 6 | EESM19 (OpenNeuro ds005185 v1.0.2) | VERIFIED | GENEActiv wrist (acceleration, temperature, light, button) plus ear-EEG | **Partial PSG at home** (EEG, EOG, chin EMG; no ECG). Two scorings per night | 20 people x 4 PSG nights = **80 scored nights**. 10 of them have 12 more nights without PSG | 287 GB in total (mostly EEG); actigraphy is in `beh/*_acti_physio.tsv.gz` | **CC0**, open | activity, mvar, temp, tod. No heart rate. Actigraphy alignment is left to the user (a shake-sync is recorded) |
| 7 | BOAS (OpenNeuro ds005555 v1.1.3) | VERIFIED | Bitbrain Ikon headband: 2 forehead EEG channels, IMU on 94 nights, **PPG pulse on 112 nights**. PSG pulse, beat and SpO2 on 104 nights; chest and abdominal belts on 62 | Lab PSG (Micromed), 3-scorer consensus with a 4th scorer for ties, AASM | 100 people, **128 nights**, age range wide (21-82) | 36 GB, BIDS EDF | **CC0**, open | rhr (PSG beat or headband pulse), spo2, resp (belts), mvar (head IMU). **Not a wrist device**, so use it for physiology slots only |

Notes:
- **Wearanize+ comes in two releases.** The restricted "Wearanize+" (doi:10.34973/j6jf-9e62) needs an emailed DUA to Radboudumc. The **OA release** (doi:10.34973/xrmf-5726, published 2026-08-12) is CC BY 4.0 and contains the same recordings and both scorers' hypnograms, but no questionnaires. Only the OA release is needed.
- **BIDSleep and SleepAccel together:** same device and file layout, so the reader in `adapters/sleepaccel.py` should carry over. BIDSleep adds clock time, which SleepAccel lacks. Treat its Dreem labels as a different reference standard and report them separately from PSG-labelled sets.
- **Reuse:** Wearanize+ OA, AAUWSS and DREAMT are all E4, so `adapters/e4common.py` covers most of the parsing. That gives about 111 open E4+PSG nights (98 + 13) before adding DREAMT's 100.

## 2. Open PSG with wearable-like proxy channels (the HMC route, no wrist device)

These fit E1 the way HMC already does: rhr, rmssd and sdnn from ECG, plus SpO2 and respiration from the PSG. None has wrist motion or skin temperature.

| Dataset | Status | What it adds | Licence and access |
|---|---|---|---|
| CinC 2018 "You Snooze You Win" (PhysioNet `challenge-2018`) | VERIFIED | 1,985 MGH sleep-lab patients. **994 training records** have AASM stages; the test-set labels were never released. EEG, EOG, EMG, ECG, SaO2, airflow and effort at 200 Hz. 266.6 GB | ODC-By 1.0, open |
| CAP Sleep Database (PhysioNet `capslpdb`) | VERIFIED | 108 PSGs (Parma) with ECG, SaO2 and airflow in most records, R&K stages, mixed sleep disorders. 40.1 GB | ODC-By 1.0, open |
| COVISLEEP (Zenodo 10527276) | VERIFIED (channel list not checked) | 93 chronic-insomnia patients (31 post-COVID), Nox A1 PSG with up to 80 channels, AASM stages by physicians. 40.7 GB | CC BY 4.0, open |
| PSG-IPA (PhysioNet `psg-ipa`) | VERIFIED | 20 PSGs scored by several experts; ECG included. Too small to train on, but useful for label-noise checks | CC BY 4.0, open |

## 3. Open, but the sleep label is not PSG or EEG (weak labels only)

| Dataset | Status | Content | Licence and access | Use |
|---|---|---|---|---|
| MMASH (PhysioNet `mmash`) | VERIFIED | 22 healthy men, 24 h: Polar H7 RR intervals plus ActiGraph wGT3X-BT. Sleep times and quality come from the actigraph's own scoring | ODbL 1.0, open, 23.5 MB | rmssd and sdnn from real RR during sleep. Labels are sleep/wake periods, not stages |
| LifeSnaps (Zenodo 7229547) | VERIFIED (record only) | 71 people, 4 months, Fitbit Sense: HR, skin temperature, SpO2, respiration rate, and Fitbit's own sleep stages | CC BY 4.0, open, 0.62 GB | Many nights for pre-training or unlabelled shift tests. Fitbit's labels are a proxy |
| ZU-PWD '25 (IEEE DataPort, doi:10.21227/2tth-wj12) | VERIFIED | 28 adults, 15 months, Empatica EmbracePlus **minute-level** HR, RMSSD, EDA, skin temperature, respiration rate, ACC and device sleep stages | CC BY, but it is a **"Standard Dataset"**: you have to log in with an IEEE DataPort subscription. That is more than a free click-through | Its channels map almost one-to-one onto E1, but the labels are the device's own output |

## 4. Good datasets that need a DUA, approval or credentialing (for the owner to decide)

| Dataset | Status | Content | What access takes |
|---|---|---|---|
| **DREAMT** v2.2.0 (PhysioNet `dreamt`) | VERIFIED | 100 sleep-clinic patients at Duke (mean age 56, BMI 34, AHI 22). E4 BVP 64 Hz, ACC 32 Hz, TEMP and EDA 4 Hz, HR, IBI. Full PSG resampled to 100 Hz (EEG, EOG, EMG, ECG, effort, airflow, SpO2). Technician 30 s stages. Timestamps are shifted to zero, so there is **no time of day** | PhysioNet **Restricted** Health Data License 1.5.0: a free PhysioNet account plus an online DUA signature. No CITI training, no credentialing, no institutional sign-off. This is the lightest DUA on the list |
| MESA Sleep (NSRR) | VERIFIED | 2,237 adults aged 45-84. Full home PSG (ECG, finger pleth, SpO2, effort) plus 7-day **Actiwatch Spectrum**, with 30 s epoch-by-epoch counts and light for 2,159 people. Raw accelerometry is not shared | NSRR data access and use agreement through an online request (the NSRR process asks for IRB or institutional details). The site carries a banner: "under review for potential modification in compliance with Administration directives" |
| MrOS Sleep, CFS, STAGES (NSRR) | VERIFIED (access page only) | MrOS: older men, PSG plus 3-5 days of actigraphy. CFS: 2,284 people, PSG. STAGES: about 1,500 clinic patients, PSG plus weeks of consumer (Huami) actigraphy | Same NSRR DAUA |
| HCHS/SOL (NSRR / BioLINCC) | VERIFIED (access page only) | Home sleep test at baseline. Raw actigraphy comes from the Sueño ancillary study, a different visit | NSRR DAUA; the full set is through BioLINCC |
| Simons Sleep Project (SFARI Base) | VERIFIED (access text) | About 200 adolescents (autistic and their siblings), **3,630 home nights**. EmbracePlus wrist (HR, skin temperature, ACC, EDA), Dreem 3 EEG headband, Withings mattress, diaries. No PSG; Dreem 3 is the reference | "Approved researchers via SFARI Base": an application with institutional approval |
| NCH Sleep DataBank v3.1.0, CPS (PhysioNet) | VERIFIED | PSG only: about 3,984 paediatric studies (NCH) and an arousal-focused set (CPS) | PhysioNet **Credentialed** licence (CITI training plus a reference) |
| Wearanize+ (restricted release) | VERIFIED | Same data as the OA release, plus questionnaires | Emailed DUA to Radboudumc. **Not needed**, because the OA release covers the signals |

## 5. Checked and rejected, or not obtainable

- **SleepAccel-Clinical** (Apple Watch acceleration plus PSG, 28 apnea patients; Sleep Advances 2026, doi:10.1093/sleepadvances/zpag051). The paper says the data are "linked from" `github.com/Arcascope/pisces2`, but the README gives no download link. The Weaver et al. paediatric set from the same paper is "not publicly available". Status: UNVERIFIED and not obtainable as of today. Asking the Arcascope authors is worth one email.
- **BiHeartS** (USI; Oura Gen 3 plus E4, 10 people x 30 nights). No PSG, and the lab page gives no download route. UNVERIFIED.
- **"Smartwatch vs forehead-EEG home" set** (Zenodo, 40 adults with Galaxy Watch 8, Xiaomi S4, Apple Watch 10, Huawei D2). Per-night hypnograms only, with no raw signals. UNVERIFIED (seen only on a secondary listing).
- **ASPEN wearable** (Figshare 33399838): 7 apnea patients, chest patch with ECG, respiration, position and temperature. It has no PSG files and no stage annotations. VERIFIED, but not useful.
- **Oura, Fitbit, Polar H10, Galaxy Watch, Garmin validation studies** (for example the Sensors 2024 study of Oura, Fitbit Sense 2 and Apple Watch 8 in 35 adults, and the Polar H10 study with N = 102). None states a public data deposit. Oura's 1,200-night PSG set is proprietary.
- **UE4W** (Zenodo, unlabelled E4), **Biostrap 24 h sample** (Zenodo 5047418, one person), **chronic insomnia actigraphy** (Zenodo 4961281, no reference): no sleep reference, or too small.
- An unofficial Hugging Face copy of DREAMT turned up in search results. Do not use it; the restricted licence still applies to it. UNVERIFIED.
- Dryad, Harvard Dataverse and Figshare API searches for "polysomnography" combined with wearable, wristband, smartwatch, actigraphy or PPG found nothing else relevant.

## 6. Ranking for E1

The ranking weighs four things: reference quality, how many E1 slots a dataset fills, the number of subjects, and how much existing adapter code it reuses.

| Rank | Dataset | Why |
|---|---|---|
| 1 | **Wearanize+ OA** | About 98 PSG-scored nights from the E4 we already parse. Fills 7 of 8 slots plus SpO2-free respiration from PPG. Two scorers allow a label-noise check. Healthy young adults at home, which is a new domain next to HMC (clinic) and SleepAccel |
| 2 | **BIDSleep** | 253 nights and multiple nights per person, which suits subject-level CV and within-person shift. Reuses the SleepAccel parser and adds tod. Its labels come from Dreem rather than PSG, so keep it as its own cohort |
| 3 | **DREAMT** (DUA) | 100 clinic patients with E4 and full PSG; the online DUA is light. No time of day. Pick it up if a click-through DUA is acceptable |
| 4 | **PSGWatch** | ECG plus two-wrist accelerometry with temperature, 37 scored nights. The second wrist allows a natural "wrong-wrist" missingness scenario |
| 5 | **AAUWSS** | Full E4 plus PSG ECG, but only 13 people. Use it as an external test site |
| 6 | **Newcastle** | Clinic patients, two wrists, motion and temperature only. A good test of the heart-channels-missing condition |
| 7 | **EESM19** | 80 home nights, motion and temperature only, alignment done by hand |
| 8 | **CinC 2018** | 994 PSG-scored subjects in the HMC style (ECG, SpO2, respiration). The largest open source of rhr/rmssd/spo2/resp against stages, but no wrist slots |
| 9 | **BOAS** | 128 nights, consensus labels, PSG pulse and SpO2, head IMU and PPG. Not a wrist device |
| 10 | MMASH, LifeSnaps | Weak labels only; usable for pre-training or shift checks |

Taken together, the open options would add roughly 98 + 253 + 37 + 28 + 13 + 80 = about **510 wearable nights** to SleepAccel's 31, from five devices and three settings (home, lab, clinic). Only Wearanize+ OA and AAUWSS carry skin temperature and IBI-grade heart data against PSG.

## Things to check after download (not verified here)

- Whether Wearanize+ OA E4 files and the PlugNPlay EDF headers keep real clock time, or whether it was shifted.
- How many PSGWatch nights have a clean EKG, and whether the XML has a usable start time.
- How well the GENEActiv temperature in Newcastle, PSGWatch and EESM19 tracks skin temperature. EESM19's own README says covers distort it.
- The exact Nox A1 channel list in COVISLEEP.
- BIDSleep heart-rate gaps per night. At about 0.2 Hz, a 5-minute bin holds roughly 60 samples when the watch is working.

## Sources (landing pages fetched)

- Wearanize+ OA: https://data.ru.nl/collections/di/dcmn/DSC_wrnzpoa_t0000925a_195 ; files at https://webdav.data.ru.nl/dcmn/DSC_wrnzpoa_t0000925a_195_v1 ; access guide at https://github.com/Niloy333/Wearanize_plus ; paper doi:10.1093/sleepadvances/zpaf094
- BIDSleep: https://physionet.org/content/bidsleep-dataset/1.0.1/
- AAUWSS: https://zenodo.org/records/16919071
- PSGWatch: https://danebadawcze.uw.edu.pl/dataset.xhtml?persistentId=doi:10.58132/DCQYO1
- Newcastle: https://zenodo.org/records/1160410
- EESM19: https://openneuro.org/datasets/ds005185
- BOAS: https://openneuro.org/datasets/ds005555
- DREAMT: https://physionet.org/content/dreamt/
- CinC 2018: https://physionet.org/content/challenge-2018/ ; CAP: https://physionet.org/content/capslpdb/ ; PSG-IPA: https://physionet.org/content/psg-ipa/ ; COVISLEEP: https://zenodo.org/records/10527276
- MMASH: https://physionet.org/content/mmash/ ; LifeSnaps: https://zenodo.org/records/7229547 ; ZU-PWD: https://ieee-dataport.org/documents/zayed-university-physiological-wellness-dataset-2025-zu-pwd-25
- NSRR: https://sleepdata.org/datasets/mesa (also /mros, /cfs, /stages, /hchs) ; MESA actigraphy: https://sleepdata.org/datasets/mesa/pages/actigraphy-introduction.md
- Simons Sleep Project: https://www.sfari.org/resource/simons-sleep-project
- NCH: https://physionet.org/content/nch-sleep/ ; CPS: https://physionet.org/content/cps-dataset-sleep/
- SleepAccel-Clinical: https://github.com/Arcascope/pisces2 ; ASPEN: https://figshare.com/articles/dataset/33399838
- Secondary listing used only for leads: https://chatppg.com/research/topics/wearable-sleep-staging-datasets
