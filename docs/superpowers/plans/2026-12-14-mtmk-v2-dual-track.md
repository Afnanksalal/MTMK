# MTMK v2 Dual-Track Implementation Plan

> **Historical implementation plan (2026-12-14).** This plan was written in commit `2912d16`, before the code. The unchecked boxes are the plan's original form, not a progress record. The work landed in commits `c22d26a` through `b67eadb` (merged in `66289ac`), and some interfaces changed during implementation; for example, confirmation scoring lives in `src/mtmk/confirm_v2.py`, not in `aggregate_v2.py`. Measured results are in [`RESULTS_V2.md`](../../RESULTS_V2.md), and the plan is not evidence for them.

**Goal:** Build, validate, train, evaluate, and TFLite-export the Dual-Track MTMK v2 system (`<100k` Edge Student distilled from a `~450k` Unconstrained Teacher, with in-graph signal cleaning/conditioning, open-licence cross-cohort masked pretraining, and causal/forward-backward sequence post-processing) across all 12 tasks without altering any v1 or CCD v2 artifact.

**Architecture:** `NetV2` embeds deterministic `SignalConditioner` cleaning (pooling-based flatline fault-to-mask and baseline-wander detrending for ECG; outlier-safe scaling, window-relative demeaning, and masked velocity for wearables), `PartialConv1d` mask-normalized stems, task-matched multi-scale bottleneck SE residual blocks, triple mask-aware temporal pooling, and diurnal persistence skips for `E4*`. `pretrain_v2` caches fold-level masked-reconstruction + cross-mask-invariance encoders on open-licence pools; `train_v2` fits `T-Unc` (`300k–600k`), `V2-Raw` (`<100k`), and privileged full-to-masked `V2-Distill` (`<100k`); `postproc_v2` adds gap-aware `V2-Causal` / `V2-Seq` HMM decoding and strictly positive `DeferralV2`; `export_v2` builds single-graph TFLite binaries with PyTorch parity checks.

**Tech Stack:** Python 3.12, PyTorch (CPU), NumPy, SciPy, scikit-learn, TensorFlow / LiteRT (`ai_edge_litert`), Matplotlib, pytest, ruff.

**Spec:** [`docs/superpowers/specs/2026-12-14-mtmk-v2-dual-track-design.md`](../specs/2026-12-14-mtmk-v2-dual-track-design.md)

## Global Constraints

- Edge Student models (`V2-Raw`, `V2-Distill`): `n_params(net) < 100_000` asserted for every task.
- Unconstrained Teacher models (`T-Unc`): `300_000 <= n_params(net) <= 600_000` asserted for every task.
- Exported TFLite models (`artifacts/export_v2/<task>/model.tflite`): parity max abs error `< 2e-5` (`< 2e-6` for classification probabilities) on 64 held-out windows and median single-thread latency `< 10 ms`.
- Non-destructive storage: never modify `artifacts/processed/*.npz`, `artifacts/models/`, `artifacts/runs/`, `artifacts/export/`, `results/<task>.json`, `results/primary_family.json`, `results/ccd2/`, `results/ccd2_real/`, or `results/export.json`.
- Zero subject leakage across train / val / test / external / confirmation splits, and zero `"dreamt"` rows in any task or pretraining pool outside `E1multi` (D28, D34).

## Review Focus

1. **Unobserved target-task slots during cross-cohort pretraining** (`E2cap` has 0% `rhr/rmssd/skin_temp`; `E1` has 0% `skin_temp`): `pretrain_v2` must fit `scaler_pre` on `X_pre` during pretraining so auxiliary channels do not clip to `+-12`, while supervised `NetV2` embeds `scaler_train` fitted strictly on `X[train_idx]`.
2. **All-missing window or all-flatline waveform input** (`M == 0` everywhere after flatline cleaning): `SignalConditioner`, `PartialConv1d`, masked attention pooling, and `DeferralV2` must emit finite outputs (never `NaN`/`Inf` from `0/0`) and match between PyTorch and TFLite.
3. **Regression `DeferralV2` with `logvar > 0` (`std > 1`) under missing channels**: `defer_score` must remain strictly positive and strictly decrease when `obs_frac` drops (`exp(-mean_slots(0.5 * logvar)) * obs_frac^lambda_cov`), never inverting sign.
4. **Non-contiguous timestamps and single-window records in `SeqPostProcessor`**: irregular time gaps `dt > step_dt` must step transition matrix `A^m` cleanly, out-of-order `start` arrays must return predictions aligned to original sample order, and single-window records must return normalized emission posteriors without error.
5. **DREAMT licence isolation and `T_ctx` mismatch in `pretrain_v2`**: auxiliary pretraining pools for `task != "E1multi"` must assert zero `"dreamt"` samples, and `T_ctx = 24` tasks must never ingest 3-bin left-padded `E2*` windows.

---

### Task 1: Expose `start` in `TaskData` & Build `models_v2.py` (`SignalConditioner`, `PartialConv1d`, `NetV2`)

**Files:**
- Modify: `src/mtmk/paths.py`, `src/mtmk/data.py`
- Create: `src/mtmk/models_v2.py`
- Test: `tests/test_models_v2.py`

**Interfaces:**
- Produces in `paths.py`: `MODELS_V2`, `RUNS_V2`, `EXPORT_V2`, `RESULTS_V2` (`Path` constants).
- Produces in `data.py`: `TaskData.start: np.ndarray` (defaults to `np.arange(len(y), dtype=np.float64)` if omitted; loaded from `d["start"]` in `data.load`).
- Produces in `models_v2.py`:
  - `EDGE_MAX_PARAMS = 100_000`, `TEACHER_MIN_PARAMS = 300_000`, `TEACHER_MAX_PARAMS = 600_000`
  - `fit_flatline_window(X: np.ndarray, M: np.ndarray, quanta: np.ndarray, min_frac: float = 0.10, pctl: float = 99.5) -> int`
  - `for_task_v2(track: str, task: TaskConfig, median: np.ndarray, iqr: np.ndarray, observed: np.ndarray | None = None, flat_win: int = 96) -> NetV2` where `track in ("edge", "teacher")`
  - `NetV2.forward(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` returning `(out, feat, obs_frac)` on raw `values` and float `mask` (`[B, T, C]`), plus `NetV2.encode(values, mask) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` for pretraining.

- [ ] **Step 1: Write failing tests in `tests/test_models_v2.py`**
  Assert: (a) parameter budgets hold across all 12 tasks (`edge < 100_000`, `300_000 <= teacher <= 600_000`); (b) waveform flatline cleaning masks out dead/stale flatlines of length `>= flat_win` and detrends a `+3.0 mV` DC offset while keeping clean QRS signals unmasked; (c) all-missing (`mask = 0`) and single-channel (`leadI`) inputs produce finite outputs with no `NaN`; (d) `E4` persistence skip matches observed mean at zero backbone weights; (e) `data.TaskData` exposes `start` backward-compatibly.
- [ ] **Step 2: Run pytest on `tests/test_models_v2.py` and verify RED**
- [ ] **Step 3: Implement `paths.py`, `data.py`, and `src/mtmk/models_v2.py`**
- [ ] **Step 4: Run `pytest tests/test_models_v2.py -q` and full unit suite to verify GREEN**
- [ ] **Step 5: Commit Task 1**

---

### Task 2: Open-Licence Cross-Cohort Self-Supervised Pretraining (`pretrain_v2.py`)

**Files:**
- Create: `src/mtmk/pretrain_v2.py`
- Test: `tests/test_pretrain_v2.py`

**Interfaces:**
- Consumes: `models_v2.NetV2`, `models_v2.for_task_v2`, `data.TaskData`, `scaling.RobustScaler`.
- Produces in `pretrain_v2.py`:
  - `corrupt_mask(M: np.ndarray, rng: np.random.RandomState, chan_keep_min: int = 1, span_frac: float = 0.30) -> tuple[np.ndarray, np.ndarray]` returning `(M_corrupt, M_target)` where `M_target = M & ~M_corrupt`.
  - `build_pretrain_corpus(task_name: str, td: TaskData, train_idx: np.ndarray, heldout_subjects: set[str]) -> tuple[np.ndarray, np.ndarray, dict]` (asserts zero subject overlap with `heldout_subjects`, asserts zero `"dreamt"` rows when `task_name != "E1multi"`, enforces `context_bins >= T_ctx`).
  - `pretrain_backbone(net: NetV2, X_pre: np.ndarray, M_pre: np.ndarray, epochs: int, batch: int, lr: float, seed: int, max_samples: int = 12_000) -> dict` (fits `scaler_pre` on `X_pre` temporarily, optimizes masked Huber reconstruction + `0.5 *` stop-grad cosine invariance, returns backbone `state_dict` excluding `conditioner` scaler buffers and fitting summary).
  - `load_or_pretrain_fold(task_name: str, fold: int, td: TaskData, train_idx: np.ndarray, heldout_subjects: set[str], flat_win: int) -> dict[str, dict]` (file-locked cache under `MODELS_V2 / task_name / f"pretrain_f{fold}.pt"`).

- [ ] **Step 1: Write failing tests in `tests/test_pretrain_v2.py`**
  Assert: (a) `scaler_pre` prevents clipping when target task has 0%-observed slots populated by auxiliary pretraining data, and transferring backbone weights leaves supervised `conditioner` `(med, iqr)` untouched; (b) `build_pretrain_corpus` raises `AssertionError` if any held-out subject or unauthorized `"dreamt"` row is injected, and skips `<24`-bin cohorts for `T_ctx = 24` tasks; (c) `pretrain_backbone` decreases self-supervised loss over 3 epochs on synthetic multi-channel signals.
- [ ] **Step 2: Run pytest on `tests/test_pretrain_v2.py` and verify RED**
- [ ] **Step 3: Implement `src/mtmk/pretrain_v2.py`**
- [ ] **Step 4: Run `pytest tests/test_pretrain_v2.py -q` to verify GREEN**
- [ ] **Step 5: Commit Task 2**

---

### Task 3: Dual-Track Curriculum, Privileged Distillation, and Calibration (`train_v2.py`)

**Files:**
- Create: `src/mtmk/train_v2.py`
- Test: `tests/test_train_v2.py`

**Interfaces:**
- Consumes: `models_v2.NetV2`, `models_v2.for_task_v2`, `missingness`.
- Produces in `train_v2.py`:
  - `curriculum_batch(task: TaskConfig, X: np.ndarray, M: np.ndarray, rng: np.random.RandomState, mode: str = "student") -> tuple[np.ndarray, np.ndarray]` (`mode="student"` draws full, `chan75/50/25`, `1..n_avail` uniform random subset including 1-channel, `block`, and 10% `stale` spans; `mode="teacher"` draws 50% `full` + 50% `chan75/50/block`).
  - `distill_loss(kind: str, student_out: torch.Tensor, teacher_out: torch.Tensor, y: torch.Tensor, n_out: int, alpha: float = 0.5, temp_kd: float = 2.0, label_smooth: float = 0.02) -> torch.Tensor`
  - `CalibrationV2` dataclass (`temperature: float`, `tau: float`, `log_prior: np.ndarray`) with `.apply_logits(logits: np.ndarray) -> np.ndarray` and `fit_calibration_v2(logits: np.ndarray, y: np.ndarray, pi_train: np.ndarray) -> CalibrationV2`.
  - `fit_v2(task: TaskConfig, track: str, net: NetV2, X: np.ndarray, M: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, seed: int, teacher_out_train: np.ndarray | None = None, groups: np.ndarray | None = None, tag: str = "") -> tuple[NetV2, dict]` (AdamW, CosineAnnealingLR, EMA `0.995`, early stopping on validation objective picking better of best-raw and EMA weights).

- [ ] **Step 1: Write failing tests in `tests/test_train_v2.py`**
  Assert: (a) `curriculum_batch(..., mode="student")` produces single-channel layouts (e.g. 1 of 12 leads) and stale-freeze spans with non-zero frequency; (b) `distill_loss` works for both `"cls"` and `"reg"` (with `NaN` targets masked) and has finite gradients; (c) `fit_v2` trains both `"teacher"` and `"edge"` (raw & distilled from precomputed teacher outputs) and improves validation loss; (d) `fit_calibration_v2` never selects `tau > 0` when doing so hurts validation accuracy by `> 0.002` or worsens validation AURC.
- [ ] **Step 2: Run pytest on `tests/test_train_v2.py` and verify RED**
- [ ] **Step 3: Implement `src/mtmk/train_v2.py`**
- [ ] **Step 4: Run `pytest tests/test_train_v2.py -q` to verify GREEN**
- [ ] **Step 5: Commit Task 3**

---

### Task 4: Gap-Aware Sequence HMM Post-Processing & Shift-Aware `DeferralV2` (`postproc_v2.py`)

**Files:**
- Create: `src/mtmk/postproc_v2.py`
- Test: `tests/test_postproc_v2.py`

**Interfaces:**
- Produces in `postproc_v2.py`:
  - `SEQ_TASKS = ("E1", "E1eeg", "E1multi", "E2cap")`
  - `DeferralV2` dataclass (`kind: str`, `lambda_cov: float`, `target_slots: tuple[int, ...]`) with `.score(prob_or_lstd: np.ndarray, obs_frac: np.ndarray) -> np.ndarray`, `.to_dict() -> dict`, and `fit_deferral_v2(kind: str, val_pred: np.ndarray, val_lstd: np.ndarray | None, val_obs_frac: np.ndarray, val_y: np.ndarray, target_slots: np.ndarray) -> DeferralV2`.
  - `SeqPostProcessor` dataclass (`transition: np.ndarray`, `prior: np.ndarray`, `step_dt: float`, `gamma: float`, `beta: float`) with:
    - `SeqPostProcessor.fit(records_train, starts_train, y_train, K, step_dt, val_records, val_starts, val_probs, val_obs_frac, val_y, deferral: DeferralV2) -> SeqPostProcessor`
    - `.filter_causal(records: np.ndarray, starts: np.ndarray, probs: np.ndarray) -> np.ndarray`
    - `.smooth_fb(records: np.ndarray, starts: np.ndarray, probs: np.ndarray) -> np.ndarray`

- [ ] **Step 1: Write failing tests in `tests/test_postproc_v2.py`**
  Assert: (a) regression `DeferralV2` with large `logvar = +4.0` (`std > 1`) stays strictly positive and ranks lower `obs_frac` strictly below higher `obs_frac` (no sign inversion); (b) `SeqPostProcessor` improves accuracy and AURC on noisy Markov sleep-like sequences, handles arbitrary time gaps `dt = 3 * step_dt` via `A^3`, preserves original sample indexing even when input rows are shuffled across records/timestamps, and handles 1-window records cleanly.
- [ ] **Step 2: Run pytest on `tests/test_postproc_v2.py` and verify RED**
- [ ] **Step 3: Implement `src/mtmk/postproc_v2.py`**
- [ ] **Step 4: Run `pytest tests/test_postproc_v2.py -q` to verify GREEN**
- [ ] **Step 5: Commit Task 4**

---

### Task 5: End-to-End v2 Runner, Paired Aggregator, TFLite Exporter, Confirmation Scorer, Plots & CLI

**Files:**
- Create: `src/mtmk/runner_v2.py`, `src/mtmk/aggregate_v2.py`, `src/mtmk/export_v2.py`, `src/mtmk/report_v2.py`
- Modify: `src/mtmk/plots.py`, `src/mtmk/cli.py`, `Makefile`
- Test: `tests/test_pipeline_v2.py`

**Interfaces:**
- `runner_v2.run_all(task_names, workers=4, threads=1)` -> writes `artifacts/models_v2/<task>/f<fold>_s<seed>/` and `artifacts/runs_v2/<task>/f<fold>_s<seed>.npz` (scoring `V2-Raw`, `V2-Distill`, `V2-Causal`, `V2-Seq`, `T-Unc` on identical `missingness.rng_for` scenario inputs as v1).
- `aggregate_v2.aggregate_all(task_names)` -> writes `results/v2/<task>.json` and `results/v2/summary.json` (paired subject-cluster bootstrap vs frozen v1 `C` and `C-ens`, plus `T-Unc - V2-Distill` edge-gap metrics).
- `aggregate_v2.evaluate_confirmation()` -> streams `2048`-window chunks on `Georgia`, `Chapman/Ningbo`, `CinC 2011`, and `Noise Holter` into `results/v2/confirmation.json` paired against frozen `results/ccd2/` and `results/ccd2_real/`.
- `export_v2.export_all(task_names)` -> exports single-graph `V2-Distill` TFLite models (`SignalConditioner` + `NetV2` + `CalibrationV2` + `DeferralV2`) to `artifacts/export_v2/<task>/{model.tflite, contract.json}`, verifies `< 2e-5` parity (`< 2e-6` cls) on 64 windows including flatline/missing channels, writes `results/v2/export.json`.
- `report_v2.render()` -> writes `docs/RESULTS_V2_TABLES.md`; `plots.py` adds `v2_vs_v1_accuracy.png`, `v2_ablation_ladder.png`, `v2_aurc_gain.png`, `v2_teacher_edge_gap.png` (skipping gracefully if `results/v2/` absent so existing `test_plots.py` stays green).
- `cli.py`: subcommands `v2-run`, `v2-aggregate`, `v2-export`, `v2-confirm`, `v2-report`, `v2-all`.

- [ ] **Step 1: Write failing end-to-end synthetic & TFLite parity tests in `tests/test_pipeline_v2.py`**
  Assert: (a) `export_v2.build_module` matches PyTorch `NetV2` + `CalibrationV2` + `DeferralV2` within `1e-5` across waveform-cleaned (`ECG`-mode with injected flatline & DC offset), wearable (`E1`-mode), short-context (`E2`-mode), and persistence-skip regression (`E4`-mode) graphs; (b) mini synthetic run -> aggregate -> report pipeline leaves v1 paths untouched and produces valid paired CIs.
- [ ] **Step 2: Run pytest on `tests/test_pipeline_v2.py` and verify RED**
- [ ] **Step 3: Implement `runner_v2.py`, `aggregate_v2.py`, `export_v2.py`, `report_v2.py`, and wire `plots.py`, `cli.py`, `Makefile`**
- [ ] **Step 4: Run `pytest -q` and `ruff check . && ruff format --check .` to verify GREEN**
- [ ] **Step 5: Commit Task 5**

---

### Task 6: Full Execution Across All 12 Tasks, Confirmation Benchmarks, Exports & Documentation Sync

- [ ] **Step 1: Run `mtmk v2-run` across all 12 tasks (ordered fastest-to-largest for immediate verification, 4 workers)**
- [ ] **Step 2: Run `mtmk v2-aggregate`, `mtmk v2-export`, `mtmk v2-confirm`, `mtmk v2-report`, and `mtmk plots`**
- [ ] **Step 3: Write `docs/RESULTS_V2.md`, add decision `D35` in `docs/DECISIONS.md`, update `README.md`, `docs/RESULTS.md`, `docs/METHODS.md`, and `docs/THREAD-CONTEXT.md`**
- [ ] **Step 4: Verify `mtmk check-data`, `ruff check .`, `ruff format --check .`, full `pytest -q`, and `git status` (confirming zero v1/CCD2 files modified and zero DREAMT model artifacts tracked)**
- [ ] **Step 5: Commit final results, figures, and documentation**
