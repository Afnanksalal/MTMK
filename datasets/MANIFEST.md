# Dataset manifest

Surveyed and link-checked 2026-12-11. Core set downloaded the same day; the additions of 2026-12-12 are listed below; verified contents, checksums and corrections are in `AUDIT.md`. Size column is the download size; on-disk sizes are in `data/STATUS.txt`. NHANES lab files (GHB, GLU, BMX, BPX, both cycles) were added for the E3 label.

## Core set (open, no DUA, downloaded and audited 2026-12-11)

| Dataset | Role | URL | Access | Licence | Size | N | Channels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WESAD | Wrist PPG + chest ECG reference, stress labels | https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx | Open, no account | Custom, scientific non-commercial (no licence file in archive) | 2.25 GB zip, 17 GB on disk | 15 subjects | E4 BVP 64 Hz, EDA 4, TEMP 4, ACC 32; chest ECG 700 Hz, EDA, EMG, resp |
| PPG-DaLiA | Naturalistic wrist PPG + ECG reference, activity | https://uni-siegen.sciebo.de/s/pfHzlTepXkiJ4jP | Open | Custom, non-commercial (no licence file in archive) | 2.86 GB zip, 23 GB on disk | 15 subjects | E4 BVP/EDA/TEMP/ACC; chest ECG 700 Hz |
| BIDMC | External validation, PPG + ECG + resp | https://physionet.org/files/bidmc/1.0.0/ | Open | ODC-BY 1.0 | <0.2 GB | 53 records x 8 min | PPG, ECG, resp at 125 Hz |
| Sleep-EDF Expanded | Channel-dropout baseline, PSG stages | https://physionet.org/files/sleep-edfx/1.0.0/ | Open | ODC-BY 1.0 | 8.7 GB | 100 subjects, 197 nights | EEG 100 Hz, EOG, EMG, resp, temp |
| SleepAccel | Wearable-only sleep check (Apple Watch HR + ACC) | https://sleepdata.org/datasets/sleepaccel/files/motion-and-heart-rate-from-a-wrist-worn-wearable-and-labeled-sleep-from-polysomnography-1.0.0.zip | Open | ODC-By 1.0 (`LICENSE.txt`) | 2.2 GB | 31 subjects | PPG HR, 3-axis ACC, PSG labels |
| HMC sleep staging 1.1 | E1 with ECG-derived HRV | https://physionet.org/content/hmc-sleep-staging/1.1/ | Open | CC BY 4.0 | 13.9 GB zip, 16 GB on disk | 151 PSG nights | EEG, EOG, EMG, ECG at 256 Hz; AASM stages |
| Wearable-device stress (PhysioNet 1.0.1) | E2, second stress cohort | https://physionet.org/content/wearable-device-dataset/1.0.1/ | Open | ODC-By 1.0 | 73 MB zip | 36 stress subjects | Empatica E4 BVP, IBI, ACC, EDA, TEMP; protocol tags |
| PTB-XL 1.0.3 | ECG lead dropout | https://physionet.org/files/ptb-xl/1.0.3/ | Open | CC BY 4.0 | 3.2 GB on disk | 21,799 records, 18,869 patients | 12-lead, 100 and 500 Hz |
| CinC 2017 | Short single-lead strips, RR reference | https://physionet.org/files/challenge-2017/1.0.0/ | Open | ODC-BY 1.0 | 1.4 GB | 8,528 records | 1-lead, 300 Hz |
| MIT-BIH Arrhythmia | Beat-level RR reference | https://physionet.org/files/mitdb/1.0.0/ | Open | ODC-BY 1.0 | 0.1 GB | 48 records | 2-lead, 360 Hz |
| NHANES 2011-12 PAM | Population actigraphy + labs | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/PAXHR_G.XPT | Open | Public domain | 0.13 GB | 6,917 | Hourly summaries only (MIMS sum, wear/sleep minutes, lux); no raw 80 Hz |
| NHANES labs (both cycles) | E3 label: HbA1c, fasting glucose, BMI, blood pressure | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/GHB_G.XPT (and GLU, BMX, BPX, `_H` cycle) | Open | Public domain | 8 MB | about 9,700 adults with PAM and HbA1c | HbA1c `LBXGH`, glucose `LBXGLU` |
| NHANES 2013-14 PAM | Second cycle, distribution shift | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/PAXHR_H.XPT | Open | Public domain | 0.15 GB | 7,776 | Same hourly summaries |
| CAPTURE-24 | Dense activity labels, 100 Hz wrist ACC | https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001 | Open | CC BY 4.0 (ORA record) | 6.9 GB | 151 | Axivity AX3, 3-axis 100 Hz |

## Added 2026-12-12 (new tasks, D25 to D26)

Data cards with channel mappings and measured coverage: `docs/datasets/`. Sizes are the data kept on disk.

| Dataset | Role | URL | Access | Licence | Size | N | Channels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wearanize+ OA PlugNPlay (v1.1) | E1multi train: E4 wrist data with expert PSG scores | https://doi.org/10.34973/xrmf-5726 | Open, no account | CC BY 4.0 | 0.45 GB kept (35 GB Parquet, read and discarded night by night) | 100 nights, 92 with an E4 | E4 ACC, BVP, EDA, TEMP, HR; ActivPAL; score tracks |
| Stress-Predict | E2multi train: balanced lab stress, E4 | https://github.com/italha-d/Stress-Predict-Dataset (commit f49d2ea) | Open | MIT | 0.09 GB | 35 subjects | E4 ACC, TEMP, IBI, BVP, EDA, HR; protocol tags |
| LifeSnaps | E4fit train: Fitbit Sense free-living, real gaps | https://doi.org/10.5281/zenodo.7229547 | Open | CC BY 4.0 | 9.1 GB unpacked | 71 participants, 67 with windows | Hourly steps, heart rate, temperature; sleep logs; HRV |
| PSGWatch | E1multi external: accelerometer-only sleep staging | https://doi.org/10.58132/DCQYO1 | Open | CC BY 4.0 | 6.1 GB (65 GB raw PSG skipped) | 43 recordings, 37 staged, 33 used | GENEActiv wrist ACC (both wrists), 20 s stage tags |
| Noise Holter Database 1.0.0 | CCD v2 real-fault confirmation (ECG1): expert noise grades | https://physionet.org/content/noise-holter-database/1.0.0/ | Open | ODC-By 1.0 | 0.18 GB | 6,130 segments, 197 patients with 9 s windows | 1 or 2 Holter leads, 200 Hz |
| CinC 2011 set A | CCD v2 real-fault confirmation (ECG12): acceptability grades | https://physionet.org/content/challenge-2011/1.0.0/ | Open | PhysioNet open access (licence text to be confirmed from the project page) | 0.67 GB with set B (set B never read) | 998 graded records | 12-lead, 500 Hz, 10 s |
| BIDSleep 1.0.1 | E1multi external: Apple Watch with Dreem headband labels, multiple nights | https://physionet.org/content/bidsleep-dataset/1.0.1/ | Open | PhysioNet open access (`LICENSE.txt` ships with the data; not read yet) | download pending | 47 people, 253 nights | Watch heart rate and ACC; Dreem hypnogram |
| DREAMT 2.2.0 | E1multi train: E4 with PSG stages | https://physionet.org/content/dreamt/2.2.0/ | PhysioNet credentialed account, data-use agreement signed | PhysioNet Restricted Health Data License 1.5.0 (D28: no values or rows in the repository) | download pending; `data_64Hz` only, about 14 GB (93 GB `data_100Hz` skipped) | 100 nights | E4 IBI, TEMP, ACC at 64 Hz; PSG stages |

## Confirmation sets for CCD v2 (downloaded 2026-12-12, untouched until scored)

| Dataset | Role | URL | Access | Licence | Size | N |
| --- | --- | --- | --- | --- | --- | --- |
| Georgia (Challenge 2021 training slice) | Primary confirmation, ECG12 | https://physionet.org/content/challenge-2021/1.0.3/ | Open | CC BY 4.0 | 1.3 GB | 10,344 records |
| Chapman-Shaoxing and Ningbo (ecg-arrhythmia 1.0.0) | Primary confirmation, ECG12 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | Open | CC BY 4.0 | 5.4 GB | 45,152 records |
| UCDDB | Secondary confirmation, E1 | https://physionet.org/content/ucddb/1.0.0/ | Open | ODC-By 1.0 | 1.3 GB | 25 records |
| MIT-BIH Polysomnographic DB | Downloaded, not an endpoint | https://physionet.org/content/slpdb/1.0.0/ | Open | ODC-By 1.0 | 0.6 GB | 18 records |

## Gated (excellent fit, needs DUA or institution)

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

- DREAMT and BIDSleep are queued one after another (`datasets/physionet_queue.sh`) because PhysioNet caps throughput per host (D32). Until they finish, `mtmk check-data` reports them as failing.
- Wearanize+ and the other added sets are downloaded by `datasets/download_core.sh` or `datasets/wearanize_extract.py`; one set can be fetched with `datasets/download_core.sh <name>`.

- WESAD and PPG-DaLiA are non-commercial. Fine for a paper (D13), not for product use.
- PhysioNet provides SHA256SUMS.txt for sleep-edfx, ptb-xl, mitdb, bidmc.
- NHANES has no minute-level PAM file published for 2013-14 at the standard path; hour/day summaries are the usable form.
- No 2024-2026 open dataset with SpO2 + temperature + PSG stages was found.
