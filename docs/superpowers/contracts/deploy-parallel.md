# Deploy parallel ownership (prod)

Cursor oversees. Agents must not edit outside their OWN paths.

| Agent | Owns |
|---|---|
| deploy-ship-moe-1 | `src/mtmk/moe/**` (groups/train/eval/mixture as needed), `tests/test_moe*.py` |
| deploy-core-1 | `src/mtmk/deploy/**` except `ingest/`, `src/mtmk/paths.py`, `tests/test_deploy*.py` (not ingest), CLI `deploy-*` |
| deploy-ingest-1 | `src/mtmk/deploy/ingest/**`, `tests/test_deploy_ingest.py` |
| deploy-android-1 | `mobile/android/**` |
| deploy-docs-1 | `docs/DEPLOY.md`, D38 in `docs/DECISIONS.md`, deploy sections in README/MOE/REPRODUCE |

## Shared constants (ship set)

```python
SHIP_TASKS = ("E1", "E1eeg", "E2", "E2act", "E2cap", "E4", "E4fit", "ECG12")
# sleep: E1, E1eeg (hard)
# state: E2, E2act, E2cap
# trends: E4, E4fit
# ecg: ECG12
# NOT shipped: E1multi, E2multi, E3, ECG1
```

Canonical definition: `mtmk.moe.groups` once ship-moe lands. Core/ingest import from there.

## Bundle path

`artifacts/deploy/f{fold}_s{seed}/` with `manifest.json`, `labels.json`, `gates/`, `experts/<task>/`.

## Conflict rule

If two agents need `cli.py`, ship-moe only adds `--research` on moe-*; core only adds `deploy-export` / `deploy-predict`. Docs do not edit `cli.py`.

## Locked after docs agent (2026-12-15)

- No `moe-train ship` alias — ship catalog is default; `--research` adds research experts.
- ECG first format: `.npy` `[samples, 12]` @ 100 Hz, leads I…V6.
- Health Connect slot table: ingest agent owns the final map; docs’ proposed map is the starting point.
- Android install: `mobile/android` README is authoritative; `./gradlew installDebug` is the entry command.
- Gate/Android parity rows in DEPLOY.md stay as targets until first measured run.
