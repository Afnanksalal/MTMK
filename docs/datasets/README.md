# Dataset cards

One card per dataset added on 2026-12-12: source, licence, what was fetched or skipped, channel and label mapping, and coverage measured on the real files. The [audit](../../datasets/AUDIT.md) and [manifest](../../datasets/MANIFEST.md) cover all datasets, including the core set and the simulated-fault confirmation cohorts.

No data are in this repository. You download every dataset from its original source, and each card gives the command. `.venv/bin/mtmk check-data` verifies your copy against `configs/datasets.json`.

| Card | Dataset | Used for | Access | Licence |
|---|---|---|---|---|
| [`bidsleep.md`](bidsleep.md) | BIDSleep 1.0.1 (Apple Watch, Dreem headband labels) | E1multi, external shift test | Open | ODC-By 1.0 |
| [`cinc2011.md`](cinc2011.md) | PhysioNet/CinC Challenge 2011, set A | ECG12, CCD v2 real-fault confirmation | Open | ODC-By 1.0 |
| [`dreamt.md`](dreamt.md) | DREAMT 2.2.0 (E4 and PSG) | E1multi, training | **Credentialed, signed data-use agreement** | PhysioNet Restricted Health Data License 1.5.0 |
| [`lifesnaps.md`](lifesnaps.md) | LifeSnaps (Fitbit Sense, free-living) | E4fit, training | Open | CC BY 4.0 |
| [`noise-holter.md`](noise-holter.md) | Noise Holter Database 1.0.0 | ECG1, CCD v2 real-fault confirmation | Open | ODC-By 1.0 |
| [`psgwatch.md`](psgwatch.md) | PSGWatch (GENEActiv wrist actigraphy and PSG stages) | E1multi, external shift test | Open | CC BY 4.0 |
| [`stress-predict.md`](stress-predict.md) | Stress-Predict (Empatica E4, lab stress) | E2multi, training | Open | MIT |
| [`wearanize.md`](wearanize.md) | Wearanize+ OA PlugNPlay v1.1 (E4 and PSG scores) | E1multi, training | Open | CC BY 4.0 |

## Roles

- **Training** sets enter the pooled tasks (E1multi, E2multi, E4fit) with 5-fold subject cross-validation. The original tasks and their results are unchanged (D25).
- **External** sets are shift tests. They are held out from training and model selection.
- **Confirmation** sets in this index provide graded faults for the [real-fault CCD study](../RESULTS_CCD2_REAL.md). MTMK v2 later reused them for retrospective evaluation.

## Data handling

- Do not redistribute the data and do not commit it. `data/` and `artifacts/` are git-ignored.
- Cite each dataset and its paper. The card lists the citation. For PhysioNet sets, also cite the platform as the project page asks.
- DREAMT requires credentialed access. Keep its values, rows, per-subject numbers, and trained E1multi models local. See [D28](../DECISIONS.md#d28-dreamt-licence) and [D34](../DECISIONS.md#d34-all-models-exported-e1multi-stays-local).
- Labels are proxies (lab stress, headband staging, graded signal quality). Nothing here supports a diagnostic claim.

## Rebuilding the numbers

Coverage figures on each card were measured with the adapter functions named on the card, from the repository root with the data downloaded. The Python snippets on the BIDSleep and DREAMT cards print aggregates only. The Wearanize+ extraction commands and the optional switches are in [`../../datasets/MANIFEST.md`](../../datasets/MANIFEST.md).
