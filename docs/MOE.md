# MoE package (deploy core)

This is the model you run on device: one package gates frozen V2-Distill specialists. The router is tiny. No second backbone is trained (D36, D37). Packaging, ingest, and the Android host are in [DEPLOY.md](DEPLOY.md) (D38).

Status: ship package is the default — registry, tiny gates, frozen V2-Distill experts (float32 by default; int8 PTQ only for E2/E2cap/E3/E4 per D39), baselines, CLI (`mtmk moe-train` / `moe-eval`), deploy export, and tests. Research experts need `--research`.

## Architecture

```
input window ──► group inputs (E1, E1eeg, E2, E4, ECG12, ...)
                      │
        ┌─────────────┴──────────────┐
        ▼                            ▼
  tiny gate (per group)      frozen V2-Distill experts (per group)
        │  weights over experts       │  logits or forecasts
        └─────────────┬──────────────┘
                      ▼
        group output: hard pick (ship); soft blend only with --research sleep
```

- Experts are the distilled edge students from v2. They stay frozen.
- Each group has one tiny gate. Gates see **mask-only** features (coverage / presence), never raw values.
- Ship groups are hard-routed: exactly one specialist answers. Soft blending exists only for the research sleep pair E1+E1multi (`--research`).
- Gates train on validation windows and score on held-out test windows with subject leakage guards across shared datasets.

## Ship groups (default)

Defined by `SHIP_TASKS` / `SHIP_GROUPS` in [`groups.py`](../src/mtmk/moe/groups.py).

| Group | Experts | Kind | Notes |
|---|---|---|---|
| `sleep` | E1, E1eeg | classification | Different inputs; free-route OK |
| `state` | E2, E2act, E2cap | classification | Shared E2 tensor — **always pin `task=`** |
| `trends` | E4, E4fit | regression | Same shape, different units / buffer keys |
| `ecg` | ECG12 | classification | 12-lead normal vs abnormal |

## Research catalog (`--research`)

| Group | Experts | Mix | Notes |
|---|---|---|---|
| `sleep` | E1, E1multi, E1eeg | soft (E1, E1multi) | E1multi is DREAMT-derived (D28/D34) |
| `state` | E2, E2multi, E2act, E2cap | hard | |
| `trends` | E4, E4fit | hard | |
| `ecg` | ECG12, ECG1 | hard | |
| `metabolic` | E3 | hard | |

Ship artifacts: `artifacts/moe/f{fold}_s{seed}/`. Research: `artifacts/moe/research/f{fold}_s{seed}/`. Same split under `results/moe/`.

## Why no second model

- Edge budget (D2): under 100k params and 10 ms per window per specialist.
- Frozen experts keep gains attributable to the gate alone.
- A few hundred gate parameters are enough; a learned feature extractor would duplicate the specialists.
- DREAMT-derived weights stay local (D28/D34).

## Train and evaluate

```bash
.venv/bin/mtmk moe-train                      # ship set, all folds/seeds
.venv/bin/mtmk moe-eval
.venv/bin/mtmk moe-train sleep ecg --fold 0 --seed 0
.venv/bin/mtmk moe-train --research           # full research package
```

`--fold` and `--seed` are repeatable. Unknown group names are rejected before import.

### Entry-point contract

```python
def run(
    groups: list[str], folds: list[int] | None, seeds: list[int] | None, *, research: bool = False
) -> dict | None: ...
```

## File map

| Path | Role |
|---|---|
| `src/mtmk/moe/groups.py` | research + ship registries |
| `src/mtmk/moe/features.py` | mask-only router features |
| `src/mtmk/moe/router.py` | TinyRouter, GroupRouter, ExpertRouter |
| `src/mtmk/moe/experts.py` | frozen V2-Distill loader |
| `src/mtmk/moe/mixture.py` | MoEPackage |
| `src/mtmk/moe/baselines.py` | rule / uniform / always_primary |
| `src/mtmk/moe/train.py` | gate training |
| `src/mtmk/moe/eval.py` | held-out eval vs baselines |
| `src/mtmk/deploy/` | bundle export, runtime, ingest (see DEPLOY.md) |
