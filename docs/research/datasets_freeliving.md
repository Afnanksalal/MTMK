# Free-living wearable datasets

> Update 2026-12-13: this is the survey as written. The Nurse stress set it lists was dropped by the owner ([D33](../DECISIONS.md)); the other sets are tracked in [`DATA_PLAN.md`](DATA_PLAN.md). LifeSnaps became the E4fit task; PMData, the KAIST watch set and the Kaggle Fitbit set are Tier 2 and not started.

Checked 12 December 2026. No data files were downloaded. A set is **open** if the files can be fetched with no data-use agreement, no credentialing, and no emailed approval. A free account that is not a DUA (Kaggle, Dryad) is noted as such.

**VERIFIED** means the repository page, its API, or the file URL was opened that day. **UNVERIFIED** means a claim comes from a paper or a card and was not re-read on the host.

This note is for two jobs the current corpus does not cover well. NHANES already has hourly activity with CDC non-wear minutes, and a lab HbA1c, but no heart rate, HRV, temperature or SpO2. CAPTURE-24 is one free-living day of wrist acceleration. WESAD, PPG-DaLiA and the PhysioNet stress sessions are lab protocols. The gap is real consumer wear over weeks, with gaps from the watch being off, charging or failing to sync, plus a label that can move (mood, stress, illness, fatigue, glucose).

## What to use

Ranked for (a) deferral under natural missingness and (b) a personal-trend head on hourly or daily series. Open sets only.

| Rank | Dataset | Why it is here | (a) gaps | (b) trend | Open? |
|---|---|---|---|---|---|
| 1 | LifeSnaps | Only open set with weeks of Fitbit HR, HRV, temperature, SpO2, sleep and stress, plus mood scales | Strong | Strong | Yes |
| 2 | PMData | Longest open minute-level Fitbit series, with daily stress, mood and fatigue | Moderate | Strong | Yes |
| 3 | KAIST watch HRV | Four weeks of 10 Hz PPG with an explicit off-wrist score; nights removed on purpose | Strong | Moderate | Yes |
| 4 | Snyder COVID zip | Individual heart-rate and step baselines around real infections | Unknown | Strong | Yes |
| 5 | Fatigue Fitbit (Evidation) | 183 people, daily fatigue, mood and pain, plus a wear-minutes column | Weak | Moderate | Yes |
| 6 | Kaggle Fitbit (MTurk) | Two months of consumer minute data, almost no outcome | Moderate | Weak | Yes |

Pull LifeSnaps and PMData first. Add the KAIST set if the deferral test needs a published missingness score rather than inferred zeros. Use the Snyder zip when the outcome should be an illness deviation from a personal baseline. Leave the scripted activity sets (WISDM, Daphnet, mHealth) out: people were told what to do for minutes, not left alone for weeks.

## Open sets, in rank order

### 1. LifeSnaps — VERIFIED

[Zenodo 10.5281/zenodo.6826682](https://zenodo.org/records/6826682), version 4, licence **CC BY 4.0** (Zenodo API). Zip 615 MB. Inside it, `fitbit.bson` is 9.7 GB; the hourly CSV is 21 MB and the daily CSV is 2 MB. Paper: [Scientific Data](https://www.nature.com/articles/s41597-022-01764-x).

71 adults, Fitbit Sense, two rounds of about nine weeks (May–July 2021, n=38; November 2021–January 2022, n=34; one person in both). Greece, Cyprus, Italy, Sweden. Signals from the Fitbit API, not raw accelerometer: heart rate, resting heart rate, HRV, nightly skin temperature, SpO2 / oxygen variation, EDA, occasional ECG, steps, distance, sleep stages, and Fitbit’s stress score, from seconds up to days. Surveys include PANAS and state anxiety; EMAs sit in the same release.

Missingness is described, not just left as holes. Mean engagement is 41 days, about 73% of study days, and the heatmaps show a decline, including a drop after New Year. Separately, export files are missing for about 3% of users for heart rate and steps and about 4% for distance, even when resting heart rate exists for all 71. That is the watch-off plus sync-gap pattern this project is missing. Best open match for both jobs. Hourly rows can feed a 168-step week; daily stress and PANAS are the outcomes.

### 2. PMData — VERIFIED, licence conflict

[Simula](https://datasets.simula.no/pmdata/) and [OSF vx4bk](https://osf.io/vx4bk/) (OSF node is public; the HTML did not render). Zip 1.4 GB. The live Simula page, fetched this day, says **CC BY 4.0**. The MMSys 2020 paper says **CC BY-NC 4.0**. The OSF API record has no licence name. A paper-only use is covered either way; do not treat the commercial status as settled.

16 people, Fitbit Versa 2, November 2019–March 2020. The paper’s sex count is twelve men and three women, which does not add to 16. Minute calories, distance and steps; heart rate “at a given time” (20,991,392 measurements); daily resting heart rate, sleep stages and sleep scores (1,836 days); heart-rate zones. PMSys wellness reports (1,747): fatigue, mood, stress, soreness and sleep quality on 1–5, sleep hours, readiness 0–10, plus injuries. Google Form meals, weight and alcohol (1,569). No SpO2 or skin temperature.

They were asked to wear the watch as much as possible, including sleep, and to exercise twice a week, so non-wear may be milder than in LifeSnaps. The page does not give a missingness rate. Still the longest open minute-level series with a daily stress and mood label, which is what a personal-trend head wants.

### 3. KAIST Galaxy Watch HRV — VERIFIED

[Figshare 10.6084/m9.figshare.28509740](https://doi.org/10.6084/m9.figshare.28509740). Figshare API: **CC BY 4.0**, 19.8 GB, of which `raw_data.zip` is 19.7 GB. The 5-minute table is 35 MB. The HTML page returned 403 to a plain fetch; the API record answered. Paper: [Scientific Data, 2025](https://www.nature.com/articles/s41597-025-05801-3).

49 healthy adults, Samsung Galaxy Watch Active 2, four weeks, non-dominant wrist. Custom app at 10 Hz: PPG, heart rate, accelerometer, gyroscope, pedometer, ambient light. They were told to charge overnight, so nights are a protocol gap. Off-wrist time was dropped from `sensor_hrv.csv`. Each 5-minute row has a `missingness_score`; a filtered file keeps score ≤ 0.35. “672 hours per person” is the study window, not valid HRV. Daily sleep diary. PHQ-9, GAD-7 and insomnia severity only three times.

Best open trace of charging and off-wrist behaviour. Weak as a drift label: three clinical scores in four weeks, and no SpO2 or skin temperature. Do not impute the nights and then call the result complete.

### 4. Snyder lab COVID-19 wearables zip — VERIFIED URL, schema UNVERIFIED

[storage.googleapis.com/.../COVID-19-Wearables.zip](https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19/COVID-19-Wearables.zip) returned HTTP 200 on 12 December 2026, 361 MB, last modified 19 October 2020. The [Nature Biomedical Engineering](https://www.nature.com/articles/s41551-020-00640-6) data note says this zip is the de-identified heart rate, steps and sleep used in the paper. The zip was not opened, so internal columns are UNVERIFIED. No separate data licence is stated there.

The cohort was 5,262 people (Fitbit, Apple Watch, Garmin and others). The released analysis is the Fitbit subset they could align to illness: 32 COVID-19 cases with data around symptom or test dates, 15 other illnesses, 73 people with no reported illness. Detection in the paper is hourly resting heart rate against a 28-day personal baseline. That is a drift head with a real onset label, on the analysed subset only.

### 5. Fatigue, Fitbit, remote — VERIFIED

[Zenodo 10.5281/zenodo.8018238](https://zenodo.org/records/8018238), **CC BY 4.0**, 8.6 MB. One month, United States, healthy volunteers plus Sjögren’s and lupus. 296 enrolled; 183 remain after requiring both sensor days and questionnaires, 3,950 days. Daily Fitbit features only: heart-rate summaries, resting heart rate, sleep minutes, and `active_fitbit__sum` (minutes the device was worn and recording). Daily and weekly surveys: fatigue, pain, mood, activity. Paper: Rao et al., Frontiers in Digital Health, 2023.

Right outcome, wrong clock. Wear time is a daily total, so it can weight a day, not show an hourly hole. Useful as a daily drift label beside LifeSnaps, not as a deferral test.

### 6. Fitbit Fitness Tracker Data (Kaggle) — page VERIFIED, card text from the public listing

[kaggle.com/datasets/arashnic/fitbit](https://www.kaggle.com/datasets/arashnic/fitbit) returned HTTP 200 on 12 December 2026. A repeat fetch was blocked (403), and an older Möbius slug returned 403, which matches a previous 404 on a dead alias. The listing card describes **CC0**, 30 Mechanical Turk Fitbit users, 12 March–12 May 2016, minute-level activity, heart rate and sleep, about 338 MB. A public mirror lists the familiar 18 files (`heartrate_seconds_merged`, hourly and minute steps, `minuteSleep`, `sleepDay`, `weightLogInfo`). The zip was not opened here, so those filenames are from the card, not a local unpack.

Heart rate is not present for every user, and weight logs are sparse. No stress, illness or mood. Worth a gap census of a consumer export. Not a trend head.

## Open, and the wrong shape

| Dataset | Status | What it actually is |
|---|---|---|
| MMASH, [PhysioNet](https://physionet.org/content/mmash/1.0.0/) | VERIFIED. Open, 23 MB, **ODbL 1.0** | 22 young men, 24 hours. Polar H7 beat-to-beat, ActiGraph, PANAS, daily stress, one night of sleep. A single day cannot test drift. |
| BIG IDEAs glycemic, [PhysioNet 1.1.3](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/) | VERIFIED. Open wget, zip 4.7 GB (34 GB unpacked), **ODC-By** | 16 adults, 8–10 days, Dexcom G6 every 5 min, Empatica E4 (BVP 64 Hz, EDA and temperature 4 Hz, accel 32 Hz, HR 1 Hz, IBI), food logs, HbA1c. Dates shifted. Authors say wear was high. Standardised breakfast every other day. Short, and a poor missingness test. |
| CGMacros, [PhysioNet 1.0.0](https://physionet.org/content/cgmacros/1.0.0/) | VERIFIED. Open wget, 627 MB, **CC BY-NC-SA 4.0** (stated on the project page; the `LICENSE.txt` object in the bucket is 0 bytes) | 45 adults, 10 days, Libre Pro (15 min) and Dexcom G6 (5 min), Fitbit Sense merged at 1 min, meals, HbA1c group (15 healthy, 16 prediabetes, 14 type 2). Breakfast and lunch were prescribed. Dates shifted by 1–2 years. Glucose trend, not long-run drift. |
| D1NAMO, [Zenodo 10.5281/zenodo.5651217](https://zenodo.org/records/5651217) | VERIFIED. **CC BY-SA 4.0**, 10.2 GB | 20 healthy and 9 type 1 diabetes, about four days, Zephyr BioHarness 3 on the chest (ECG, breathing, accel), glucose and food photos. Real life, but a chest strap over a few days, with separate session files. |
| Nurse stress, [Dryad 10.5061/dryad.5hqbzkh6f](https://datadryad.org/dataset/doi:10.5061/dryad.5hqbzkh6f) | VERIFIED. Files listed (1.16 GB). Download requires a Dryad login. Site-wide reuse policy is **CC0**; this record’s abstract still says “upon request” | 15 nurses, about one week of shifts, April–May and Nov–Dec 2020, Empatica E4 (EDA, HR, temperature, IBI, BVP, accel). Some CSVs are empty (device failure). Shift stress labels. Too short for a personal baseline, and it is a workplace, not a full day at home. |
| ExtraSensory, [extrasensory.ucsd.edu](http://extrasensory.ucsd.edu/) | VERIFIED. Free download. Licence is “cite Vaizman et al.”, not a CC deed | 60 people, about one week in 2015–16, personal phone plus a Pebble. A 20-second burst each minute; watch accel at 25 Hz when the watch is there. Context labels, not illness. Watch and location drop out. No heart rate. |
| Depresjon, [Simula](https://datasets.simula.no/depresjon/) | VERIFIED. 5.4 MB, citation required, no CC deed on the page | 23 depressed patients and 32 controls, Actiwatch, activity counts each minute, MADRS at the start and end of the recording. Days vary. Activity only. Zeros mix sleep and non-wear. |
| StudentLife, [Dartmouth](https://studentlife.cs.dartmouth.edu/dataset.html) | VERIFIED page. No licence stated | First release: 48 students, 10 weeks, Android phone, EMA stress and mood, grades. Not a watch physiology set. Later StudentLife waves mention wearables; a public wearable dump was not found. |
| WISDM, Daphnet, mHealth | VERIFIED on UCI. WISDM is **CC BY 4.0**; the other two cards state no licence | Scripted minutes, not free-living weeks. WISDM: 51 people, 18 activities, 3 min, phone and watch at 20 Hz. Daphnet: lab walks, freeze-of-gait accel. mHealth: 10 people, 12 activities, 50 Hz, chest ECG; the card says no missing values. |
| Corona-Datenspende vital signs | Page text VERIFIED. **CC BY 4.0**, [Zenodo 10.5281/zenodo.8229284](https://doi.org/10.5281/zenodo.8229284) | District-level means of resting heart rate, steps and sleep, April 2020–December 2022, many watch brands. No person id. Cannot test a personal trend. |

## Gated: do not plan on these until someone signs

The papers sometimes say “public”. The repository terms win.

| Dataset | What you would get | What is required | Checked |
|---|---|---|---|
| Homekit2020 | 5,034 Fitbit users, mean 114 days, minute steps, heart rate and sleep, daily symptoms, PCR flu. About 9.8% of each day missing | Synapse account plus approval (`syn22803188`); the README says several business days. [GitHub](https://github.com/behavioral-data/Homekit2020). Cohort figures from the CHIL 2023 paper |
| GLOBEM 1.1 | 497 people, four springs of about 10 weeks. Fitbit activity and sleep as **features**, not raw samples, plus PHQ-4 and BDI-II. High missingness is stated | PhysioNet credentialing, CITI “Data or Specimens Only Research”, DUA 1.5.0. [VERIFIED](https://physionet.org/content/globem/1.1/) |
| mcPHASES 1.0.1 | 42 people, two 3-month blocks (20 returned). Fitbit Sense, Dexcom G6 in round 1, daily hormones and symptoms. Blanks kept. Day-in-study dates | Same PhysioNet credentialing, CITI and DUA. [VERIFIED](https://physionet.org/content/mcphases/1.0.1/) |
| OhioT1DM | 12 people, type 1 diabetes, 8 weeks. CGM every 5 min, insulin, meals, self-reported stress, sleep and illness, plus a fitness band | Institutional-email request; encrypted zip in reply. [VERIFIED](https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/OhioT1DM-dataset.html) |
| COVID-RED | About 17,825 people, Ava bracelet at night, daily symptoms, PCR. `wd_20230515.csv` is 182 MB on the record | Not a direct download. UMC Utrecht request form plus a Data Sharing Agreement. The trial paper’s “publicly available” line is out of date. [VERIFIED API](https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/FW9PO7) |
| TemPredict | Oura Ring, large cohort, temperature, HR, HRV, respiration, activity, daily symptoms, a small PCR subset | Email the investigators; written promise not to copy or share. Oura blocks a third-party release. VERIFIED in the data notes |
| DETECT (Scripps) | Daily resting heart rate, activity and sleep from Fitbit or HealthKit / Google Fit, symptoms, tests, Long COVID follow-up | Scripps IRB registration and a no-sharing pledge. No public archive. VERIFIED in the 2020 and 2024 data notes |
| All of Us Fitbit | Minute heart rate and steps for many thousands. Registered tier date-shifts by 1–365 days, which breaks illness calendars | Institutional DUA and Researcher Workbench. US academic, nonprofit or health-care only. Controlled tier keeps real dates. [VERIFIED](https://www.researchallofus.org/data-tools/data-access/) |
| TILES-2018 | 212 hospital workers, 10 weeks, Fitbit and surveys. Main record about 100 GB | Signed DUA and a login. VERIFIED in the Scientific Data paper |
| K-EmoPhone | 77 students, 7 days, watch physiology and 5,582 emotion, stress and attention labels | Restricted Zenodo record, then a second user-agreement form. [VERIFIED](https://zenodo.org/records/7606611) |

If a DUA is ever acceptable, the order is Homekit2020 (illness and a published missing rate), mcPHASES (cycle, temperature, glucose, blanks kept), then GLOBEM (depression, but features rather than samples). OhioT1DM is the glucose set with the longest free-living window and explicit stress and illness tags, at the cost of an email gate and n=12.

## Bottom line

LifeSnaps is the first download: hourly heart rate, HRV, temperature, SpO2, sleep and stress, with non-wear written up rather than filled in. PMData adds five months and a daily wellness score if the licence conflict is cited honestly. The KAIST watch set is the one to use when the question is specifically “the watch was charging or off the wrist”. The Snyder zip is the small open illness-onset set; Homekit2020 is the same idea at a scale that requires an approval. Scripted HAR sets, one-day MMASH, and district-average Corona-Datenspende do not answer either question.
