# MTMK

Minimal Temporal Metabolic Knowledge: a public-data study of selective prediction and deferral for lightweight wearable models under sensor missingness.

This is a separate research project from Nyvra. No product code, no clinical claims, no user data.

## Status

- Dataset survey and link verification: 2026-12-11.
- Core open datasets: downloaded, checksum-verified where a checksum exists, and audited (`datasets/AUDIT.md`). 62 GB in `data/`, not committed.
- Design, decisions, and handoff brief: written.
- Code: adapters, splits, masked TCN, baselines A to C and CCD run on E1 to E4 (`docs/RESULTS.md`). TFLite export and latency are not done.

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
| `docs/RESULTS.md`, `docs/RESULTS_TABLES.md` | First results, limits, leakage notes |
| `results/` | Raw per-seed and summary JSON |
| `tests/test_invariants.py` | Param cap, split disjointness, mask-only-removes, no thyroid head |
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
  src/mtmk/             # adapters, splits, missingness, masked TCN, experiment runner
  scripts/              # check_data, build_windows, run_experiments, mask_control, make_results_md
  configs/              # schema.json, datasets.json now; scenario configs (to build)
```

## Non-negotiables

- Public data only.
- Subject-grouped splits, no leakage.
- Train-only standardisation.
- NaN plus mask for missing channels, never silent imputation.
- Every result reports coverage and abstention behaviour, not just accuracy.
- No Nyvra branding, no product framing, no diagnostic claims.
