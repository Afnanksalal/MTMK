# MTMK

Minimal Temporal Metabolic Knowledge: a public-data study of selective prediction and deferral for lightweight wearable models under sensor missingness.

This is a separate research project from Nyvra. No product code, no clinical claims, no user data.

## Status

- Dataset survey and link verification: 2026-12-11.
- Core open datasets: downloading, to be moved into `data/`.
- Design, decisions, and handoff brief: written.
- Code: not started.

## Docs

| File | What it holds |
| --- | --- |
| `docs/DESIGN.md` | Schema, four tensor contracts, cleaning, splits, missingness protocol, experiments |
| `docs/DECISIONS.md` | Decision log with reasons |
| `docs/THREAD-CONTEXT.md` | Handoff brief so a fresh thread can start cold |
| `docs/READING.md` | Orientation reading, grouped by question |
| `datasets/MANIFEST.md` | Verified dataset inventory: URLs, access, licences, roles |
| `datasets/download_core.sh` | Reproducible download of the open core set |

## Layout

```
mtmk/
  docs/
  datasets/
  data/                 # downloaded data, not committed
  src/mtmk/             # adapters, cleaning, windows, splits (to build)
  scripts/              # build dataset, run experiments (to build)
  configs/              # schema and scenario configs (to build)
```

## Non-negotiables

- Public data only.
- Subject-grouped splits, no leakage.
- Train-only standardisation.
- NaN plus mask for missing channels, never silent imputation.
- Every result reports coverage and abstention behaviour, not just accuracy.
- No Nyvra branding, no product framing, no diagnostic claims.
