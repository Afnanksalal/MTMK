# Dataset manifest

This manifest records dataset sources, acquisition commands, benchmark roles, and access terms. Surveyed and link-checked 2026-12-11. The core set was downloaded the same day; the additions of 2026-12-12 are listed below. Verified contents, checksums and corrections are in [`AUDIT.md`](AUDIT.md). Per-dataset data cards for the 2026-12-12 additions are in [`../docs/datasets/`](../docs/datasets/README.md). Machine-readable locations, licences and expected file counts are in `configs/datasets.json`.

## At a glance

- **No data are in this repository.** `data/` and `artifacts/` are git-ignored. You download every dataset yourself from its original source with the commands below.
- **24 datasets are downloaded, plus the NHANES lab files.** 16 are modelled (training, validation and external shift tests), 5 are untouched confirmation sets for CCD v2, 2 validate the signal pipeline (`mtmk reliability`), and 1 (MIT-BIH Polysomnographic) is downloaded but not an endpoint. Details are in [Benchmark usage](#benchmark-usage).
- **Access:** 23 of the 24 are open: no account, no agreement. **DREAMT is the exception.** It needs a PhysioNet credentialed account and a signed data-use agreement for that project, and it must not be redistributed.
- **Size:** about 85 GB for the core set (`./datasets/download_core.sh`), and 144 GiB on disk with every addition (measured with `du -sh data` on the maintainer's host). Archives are unpacked from a temporary directory, so keep extra free space; the core downloader aborts below 30 GiB free.
- **Check your copy:** `.venv/bin/mtmk check-data` compares `data/` with `configs/datasets.json` (verified marker, expected file counts, status file, no partial or failed downloads). It checks every dataset in the config, including DREAMT, so it reports FAIL for DREAMT if you do not have access.

## How to get the data

Run from the repository root after [setting up the environment](../README.md#quick-start). Every download is written to `<name>.part` or a temporary directory and renamed only after it passes its checks. A rerun resumes. A dataset is skipped only when its `.verified` marker exists. The downloader writes one status line per dataset to `data/STATUS.txt` (local file, not in git).

| What | Command | Needs |
| --- | --- | --- |
| Core set (everything in the first table below, plus the confirmation sets UCDDB, MIT-BIH Polysomnographic, Georgia and Chapman/Ningbo) | `./datasets/download_core.sh` (or `make data`) | Internet, `curl`, `unzip`, about 85 GB |
| One dataset | `./datasets/download_core.sh <name>`, for example `./datasets/download_core.sh hmc` | Names: `nhanes nhanes-labs mitdb bidmc cinc2017 sleepaccel wesad ppg-dalia sleep-edfx ptb-xl capture24 wearable-stress hmc ucddb slpdb ecg-arrhythmia georgia dreamt psgwatch noise-holter cinc2011 bidsleep lifesnaps stress-predict` |
| Added sets (PSGWatch, LifeSnaps, Stress-Predict, Noise Holter, CinC 2011, DREAMT, BIDSleep, Wearanize+) | `make data-extra` | DREAMT needs access first (below). Wearanize+ needs `pyarrow` (installed with the package) |
| PhysioNet sets queued one after another | `./datasets/physionet_queue.sh noise-holter cinc2011 dreamt bidsleep` | PhysioNet caps each host at about 330 KB/s on the reference host (D32). Allow many hours for the DREAMT and BIDSleep transfers |
| Wearanize+ only | `.venv/bin/python datasets/wearanize_extract.py --jobs 3`, then `.venv/bin/python -m mtmk.adapters.wearanize_scores` | Each 200-450 MB source night is downloaded, checked against the publisher `MANIFEST.txt`, reduced and deleted. 0.5 GB is kept of 35 GB |
| Verify | `.venv/bin/mtmk check-data` | Exit code 0 means every check passed |

Optional switches (not needed for any MTMK task): `DREAMT_100HZ=1` also fetches `data_100Hz/` (about 93 GB), `PSGWATCH_RAW=1` also fetches the 65 GB raw PSG.

### DREAMT access (the only gated dataset)

1. Create a PhysioNet account and complete PhysioNet credentialing.
2. Sign the data-use agreement on https://physionet.org/content/dreamt/2.2.0/.
3. Put your PhysioNet login in `~/.netrc` for `physionet.org`. The downloader reads it with `curl --netrc`, so the password never appears on a command line or in the log.
4. Run `./datasets/download_core.sh dreamt` (or `make data-extra`).

`make data-extra` always attempts DREAMT (the queue retries it up to 5 times). Without access, run its commands one by one and leave `dreamt` out.

Without DREAMT, every task that does not list it still works. E1multi is defined to include DREAMT (`configs/tasks.json`), so rebuilding E1multi and reproducing the v2 E1multi numbers needs your own DREAMT access. The published results were produced with it.

## Benchmark usage

Where each dataset enters the benchmark (`configs/tasks.json`, `docs/DESIGN.md`). "Modelled" tasks use 5-fold subject cross-validation, except where marked. An "external" set is never used for training or model selection. A "confirmation" set was frozen before it was scored (`docs/PREREGISTRATION_CCD2.md`, `docs/PREREGISTRATION_CCD2_REAL.md`).

| Dataset | Tasks | Role |
| --- | --- | --- |
| SleepAccel | E1, E1multi | modelled |
| HMC sleep staging | E1, E1multi | modelled |
| Sleep-EDF Expanded | E1eeg | modelled (cassette nights); telemetry nights are the external shift test |
| WESAD | E2, E2multi | modelled |
| Wearable-device stress (PhysioNet) | E2, E2multi | modelled |
| PPG-DaLiA | E2act | modelled |
| CAPTURE-24 | E2cap | modelled |
| NHANES 2011-12 and 2013-14 (PAM, demographics) | E3, E4 | modelled |
| NHANES labs (GHB, GLU, BMX, BPX) | E3 | label source (HbA1c group) |
| PTB-XL | ECG12 | modelled (holdout protocol, 3 seeds) |
| CinC 2017 | ECG1 | modelled |
| DREAMT | E1multi | modelled (credentialed) |
| Wearanize+ OA | E1multi | modelled |
| Stress-Predict | E2multi | modelled |
| LifeSnaps | E4fit | modelled |
| PSGWatch | E1multi | external |
| BIDSleep | E1multi | external |
| Georgia (Challenge 2021 slice) | CCD v2, ECG12 | confirmation (primary) |
| Chapman-Shaoxing and Ningbo | CCD v2, ECG12 | confirmation (primary) |
| UCDDB | CCD v2, E1 | confirmation (secondary) |
| Noise Holter Database | CCD v2 real faults, ECG1 | confirmation |
| CinC 2011, set A | CCD v2 real faults, ECG12 | confirmation (set B is never read) |
| MIT-BIH Arrhythmia | `mtmk reliability` | signal validation (R-peak detection) |
| BIDMC | `mtmk reliability` | signal validation (HR from PPG against ECG) |
| MIT-BIH Polysomnographic | none | downloaded, not an endpoint |

The v2 dual-track benchmark ([`../docs/RESULTS_V2.md`](../docs/RESULTS_V2.md)) reuses these tasks, splits and confirmation cohorts and adds no dataset. Its self-supervised pretraining pools draw only on other listed datasets and never on DREAMT (`src/mtmk/pretrain_v2.py`, D28, D34).

## Core set (open, no DUA, downloaded and audited 2026-12-11)

| Dataset | Role | URL | Access | Licence | Size | N | Channels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WESAD | E2: wrist PPG + chest ECG reference, stress labels | https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx | Open, no account | Custom, scientific non-commercial (no licence file in archive) | 2.25 GB zip, 17 GB on disk | 15 subjects | E4 BVP 64 Hz, EDA 4, TEMP 4, ACC 32; chest ECG 700 Hz, EDA, EMG, resp |
| PPG-DaLiA | E2act: naturalistic wrist PPG + ECG reference, activity | https://uni-siegen.sciebo.de/s/pfHzlTepXkiJ4jP | Open | Custom, non-commercial (no licence file in archive) | 2.86 GB zip, 23 GB on disk | 15 subjects | E4 BVP/EDA/TEMP/ACC; chest ECG 700 Hz |
| BIDMC | Signal validation: PPG + ECG + resp | https://physionet.org/files/bidmc/1.0.0/ | Open | ODC-BY 1.0 | <0.2 GB | 53 records x 8 min | PPG, ECG, resp at 125 Hz |
| Sleep-EDF Expanded | E1eeg: EEG sleep staging with channel dropout, PSG stages | https://physionet.org/files/sleep-edfx/1.0.0/ | Open | ODC-BY 1.0 | 8.7 GB | 100 subjects, 197 nights | EEG 100 Hz, EOG, EMG, resp, temp |
| SleepAccel | E1: wearable-only sleep staging (Apple Watch HR + ACC) | https://sleepdata.org/datasets/sleepaccel/files/motion-and-heart-rate-from-a-wrist-worn-wearable-and-labeled-sleep-from-polysomnography-1.0.0.zip | Direct download | ODC-By 1.0 (`LICENSE.txt`) | 2.2 GB | 31 subjects | PPG HR, 3-axis ACC, PSG labels |
| HMC sleep staging 1.1 | E1: sleep staging with ECG-derived HRV | https://physionet.org/content/hmc-sleep-staging/1.1/ | Open | CC BY 4.0 | 13.9 GB zip, 16 GB on disk | 151 PSG nights | EEG, EOG, EMG, ECG at 256 Hz; AASM stages |
| Wearable-device stress (PhysioNet 1.0.1) | E2: second stress cohort | https://physionet.org/content/wearable-device-dataset/1.0.1/ | Open | ODC-By 1.0 | 73 MB zip | 36 stress subjects | Empatica E4 BVP, IBI, ACC, EDA, TEMP; protocol tags |
| PTB-XL 1.0.3 | ECG12: ECG lead dropout | https://physionet.org/files/ptb-xl/1.0.3/ | Open | CC BY 4.0 | 3.2 GB on disk | 21,799 records, 18,869 patients | 12-lead, 100 and 500 Hz |
| CinC 2017 | ECG1: short single-lead strips, RR reference | https://physionet.org/files/challenge-2017/1.0.0/ | Open | ODC-BY 1.0 | 1.4 GB | 8,528 records | 1-lead, 300 Hz |
| MIT-BIH Arrhythmia | Signal validation: beat-level RR reference | https://physionet.org/files/mitdb/1.0.0/ | Open | ODC-BY 1.0 | 0.1 GB | 48 records | 2-lead, 360 Hz |
| NHANES 2011-12 PAM | E3, E4: population actigraphy + labs | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/PAXHR_G.XPT | Open | Public domain | 0.13 GB | 6,917 | Hourly summaries only (MIMS sum, wear/sleep minutes, lux); no raw 80 Hz |
| NHANES labs (both cycles) | E3 label: HbA1c, fasting glucose, BMI, blood pressure | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/GHB_G.XPT (and GLU, BMX, BPX, `_H` cycle) | Open | Public domain | 8 MB | about 9,700 adults with PAM and HbA1c | HbA1c `LBXGH`, glucose `LBXGLU` |
| NHANES 2013-14 PAM | E3, E4: second cycle, distribution shift | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/PAXHR_H.XPT | Open | Public domain | 0.15 GB | 7,776 | Same hourly summaries |
| CAPTURE-24 | E2cap: dense activity labels, 100 Hz wrist ACC | https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001 | Open | CC BY 4.0 (ORA record) | 6.9 GB | 151 | Axivity AX3, 3-axis 100 Hz |

## Added 2026-12-12 (new tasks, D25 to D26)

Data cards with channel mappings and measured coverage: [`../docs/datasets/`](../docs/datasets/README.md). Sizes are the data kept on disk. All eight are downloaded and verified (`data/STATUS.txt`).

| Dataset | Role | URL | Access | Licence | Size | N | Channels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wearanize+ OA PlugNPlay (v1.1) | E1multi train: E4 wrist data with expert PSG scores | https://doi.org/10.34973/xrmf-5726 | Open, no account | CC BY 4.0 | 0.45 GB kept (35 GB Parquet, read and discarded night by night) | 100 nights, 92 with an E4 | E4 ACC, BVP, EDA, TEMP, HR; ActivPAL; score tracks |
| Stress-Predict | E2multi train: balanced lab stress, E4 | https://github.com/italha-d/Stress-Predict-Dataset (commit f49d2ea) | Open | MIT | 0.09 GB | 35 subjects | E4 ACC, TEMP, IBI, BVP, EDA, HR; protocol tags |
| LifeSnaps | E4fit train: Fitbit Sense free-living, real gaps | https://doi.org/10.5281/zenodo.7229547 | Open | CC BY 4.0 | 9.1 GB unpacked | 71 participants, 67 with windows | Hourly steps, heart rate, temperature; sleep logs; HRV |
| PSGWatch | E1multi external: accelerometer-only sleep staging | https://doi.org/10.58132/DCQYO1 | Open | CC BY 4.0 | 6.1 GB (65 GB raw PSG skipped) | 43 recordings, 37 staged, 33 used | GENEActiv wrist ACC (both wrists), 20 s stage tags |
| Noise Holter Database 1.0.0 | CCD v2 real-fault confirmation (ECG1): expert noise grades | https://physionet.org/content/noise-holter-database/1.0.0/ | Open | ODC-By 1.0 | 0.18 GB | 6,130 segments, 197 patients with 9 s windows | 1 or 2 Holter leads, 200 Hz |
| CinC 2011 set A | CCD v2 real-fault confirmation (ECG12): acceptability grades | https://physionet.org/content/challenge-2011/1.0.0/ | Open | ODC-By 1.0 (project page, read 2026-12-13) | 0.67 GB with set B (set B never read) | 998 graded records | 12-lead, 500 Hz, 10 s |
| BIDSleep 1.0.1 | E1multi external: Apple Watch with Dreem headband labels, multiple nights | https://physionet.org/content/bidsleep-dataset/1.0.1/ | Open | ODC-By 1.0 (`LICENSE.txt` ships with the data) | 28 GB unpacked (6.4 GB project zip) | 47 people, 253 nights | Watch heart rate and ACC; Dreem hypnogram |
| DREAMT 2.2.0 | E1multi train: E4 with PSG stages | https://physionet.org/content/dreamt/2.2.0/ | **PhysioNet credentialed account and signed data-use agreement** (see above) | PhysioNet Restricted Health Data License 1.5.0 (D28: no values or rows in the repository, no sharing of access) | 14 GB, `data_64Hz` only (93 GB `data_100Hz` skipped) | 100 nights | E4 IBI, TEMP, ACC at 64 Hz; PSG stages |

## Confirmation sets for CCD v2 (downloaded 2026-12-12, untouched until scored)

Part of the core download (`./datasets/download_core.sh`). Used only to score frozen models; never for training or model selection.

| Dataset | Role | URL | Access | Licence | Size | N |
| --- | --- | --- | --- | --- | --- | --- |
| Georgia (Challenge 2021 training slice) | Primary confirmation, ECG12 | https://physionet.org/content/challenge-2021/1.0.3/ | Open | CC BY 4.0 | 1.3 GB | 10,344 records |
| Chapman-Shaoxing and Ningbo (ecg-arrhythmia 1.0.0) | Primary confirmation, ECG12 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | Open | CC BY 4.0 | 5.4 GB | 45,152 records |
| UCDDB | Secondary confirmation, E1 | https://physionet.org/content/ucddb/1.0.0/ | Open | ODC-By 1.0 | 1.3 GB | 25 records |
| MIT-BIH Polysomnographic DB | Downloaded, not an endpoint | https://physionet.org/content/slpdb/1.0.0/ | Open | ODC-By 1.0 | 0.6 GB | 18 records |

## Restrictions

The project is a research paper and a reproducible benchmark. There is no product and no commercialisation (D13).

- **Do not redistribute data.** Each dataset keeps its own licence. This repository holds no raw data, windows or processed copies.
- **DREAMT:** credentialed. Never share your access. Never publish DREAMT values, rows, fixtures or per-subject results; only pooled aggregates may be reported (D28). The E1multi model was trained partly on DREAMT. It stays local and unpublished until the PhysioNet licence terms for derived models are checked (D34).
- **WESAD and PPG-DaLiA:** the providers describe scientific, non-commercial use with credit to the owners. See the [WESAD source terms](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) and [PPG-DaLiA source terms](https://kristofvl.github.io/usi/data_ppgdalia.html).
- **Attribution:** ODC-By, CC BY and MIT sets require attribution. Cite every dataset you use; each data card in `docs/datasets/` gives the citation for its set. PhysioNet asks for its platform citation on every PhysioNet set. `CITATION.cff` covers the software only.
- **Public domain:** NHANES (CDC/NCHS).
- Labels such as lab stress, activity class, HbA1c group or Dreem staging are proxies, and are named as such in the results. Nothing here supports a diagnostic claim.

## Gated or not used

These were surveyed on 2026-12-11 as candidates and are **not used in the benchmark**. Access terms are from that survey and were not re-checked.

| Dataset | Role | Access | Blocker for solo author |
| --- | --- | --- | --- |
| SHHS, MESA, CFS, MrOS, CHAT, WSC | Scale, clinical outcomes | NSRR account + DUA | Free account, attestation, 3 week review |
| MIMIC-IV / eICU | Real missingness in clinical vitals | Credentialed, CITI training | Supervisor/reference, slow |
| MIMIC-IV-ECG | 800k 12-lead ECGs, genuinely open | ODbL, anonymous download | None; 90 GB |
| UK Biobank | Population scale | Paid + institutional sponsor | Fee, institution |
| All of Us | EHR + Fitbit subset | DUA + institution | No raw accelerometry |
| CLAS | ECG + PPG + EDA, cognitive load | Free IEEE account | Account terms |
| TIHM raw | Dementia monitoring | Surrey application | Institutional ethics statement likely |

## Excluded

- VitalDB: 95 GB, OR waveforms, no wrist data, not needed.
- Nurse stress (Dryad): dropped by the owner's decision (D33); Stress-Predict covers balanced E4 stress data.
- Kaggle Fitbit: link returned 404 to this host; minute aggregates only.
- Stanford Open Oximetry: no dataset endpoint found, DUA.
- KALIS: no public record found in any index; unresolved.

## Notes

- NHANES lab files (GHB, GLU, BMX, BPX, both cycles) were added after the first survey for the E3 label.
- PhysioNet provides SHA256SUMS.txt for sleep-edfx, ptb-xl, mitdb, bidmc and the other PhysioNet projects that `download_core.sh` verifies; checksum results per dataset are in `AUDIT.md`.
- NHANES has no minute-level PAM file published for 2013-14 at the standard path; hour/day summaries are the usable form.
- No 2024-2026 open dataset with SpO2 + temperature + PSG stages was found.
- Do not run `./datasets/download_core.sh wearanize`. That function is the abandoned full-release path (the script header says Wearanize+ is fetched by `datasets/wearanize_extract.py` instead); on success it would replace the reduced `data/wearanize` with the 35 GB release. Use the extractor.
