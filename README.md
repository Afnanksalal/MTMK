# MTMK

Minimal Temporal Metabolic Knowledge: a public-data study of selective prediction and deferral for lightweight wearable models under sensor missingness.

This is a separate research project from Nyvra. No product code, no clinical claims, no user data.

## Status

- Dataset survey and link verification: 2026-12-11.
- Core open datasets: downloading.
- Design: `docs/DESIGN.md`.

## Layout

```
mtmk/
  docs/DESIGN.md
  datasets/MANIFEST.md
  datasets/download_core.sh
  data/                 # downloaded data, not committed
  src/mtmk/             # adapters, cleaning, windows, splits, training
  scripts/              # build dataset, run experiments
  configs/              # schema and scenario configs
```

## Non-negotiables

- Public data only.
- Subject-grouped splits, no leakage.
- Train-only standardisation.
- Mask plus NaN for missing channels, never silent imputation.
- Every result reports coverage and abstention behaviour, not just accuracy.
