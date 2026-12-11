# MTMK

Minimal Temporal Metabolic Knowledge: a public-data study of selective prediction and deferral for lightweight wearable models under sensor missingness.

This is a separate research project from Nyvra. No product code, no clinical claims, no user data.

## Status

- Dataset survey and link verification: 2026-12-11.
- Core open datasets: downloaded, checksum-verified where a checksum exists, and audited (`datasets/AUDIT.md`). 62 GB in `data/`, not committed.
- Design, decisions, and handoff brief: written.
- Code: not started.

## Docs

| File | What it holds |
| --- | --- |
| `docs/DESIGN.md` | Schema, four tensor contracts, cleaning, splits, missingness protocol, experiments |
| `docs/DECISIONS.md` | Decision log with reasons |
| `docs/THREAD-CONTEXT.md` | Handoff brief so a fresh thread can start cold |
| `docs/READING.md` | Orientation reading, grouped by question |
| `datasets/MANIFEST.md` | Dataset inventory: URLs, access, licences, roles |
| `datasets/AUDIT.md` | What is actually on disk: files, subjects, channels, labels, head coverage, licences |
| `datasets/audit_probe.py` | Read-only facts probe behind the audit |
| `docs/codebooks/` | CDC NHANES PAXHR codebooks for both cycles |
| `requirements-audit.txt` | Pinned packages for the probe |
| `configs/schema.json` | Channel registry, per-head slot order, unit rules, label mappings (machine-readable twin of DESIGN) |
| `configs/datasets.json` | Dataset to head map, licence, checksum type |
| `scripts/check_data.py` | Confirms `data/` matches the audit and configs; run it after any download |
| `datasets/download_core.sh` | Reproducible, checksum-verifying download of the open core set |

## Layout

```
mtmk/
  docs/
  datasets/
  data/                 # downloaded data, not committed
  src/mtmk/             # adapters, cleaning, windows, splits (to build)
  scripts/              # check_data.py now; build dataset, run experiments (to build)
  configs/              # schema.json, datasets.json now; scenario configs (to build)
```

## Non-negotiables

- Public data only.
- Subject-grouped splits, no leakage.
- Train-only standardisation.
- NaN plus mask for missing channels, never silent imputation.
- Every result reports coverage and abstention behaviour, not just accuracy.
- No Nyvra branding, no product framing, no diagnostic claims.
