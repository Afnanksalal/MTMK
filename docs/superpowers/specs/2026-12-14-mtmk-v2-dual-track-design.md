# MTMK v2 Dual-Track Upgrade Design (Approach C)

> **Historical design (2026-12-14).** This spec was approved before any v2 code was written, in commit `2912d16`. It records intent, not results. Parameter counts, latencies and expected gains below are estimates made before implementation. What was built and measured is in [`RESULTS_V2.md`](../../RESULTS_V2.md), [`RESULTS_V2_TABLES.md`](../../RESULTS_V2_TABLES.md) and decision D35 in [`DECISIONS.md`](../../DECISIONS.md). For example, the exported edge models have 51,875 to 73,362 parameters. All v2 comparisons, including the ECG confirmation comparisons, are retrospective and exploratory. They are not pre-registered tests.

**Date:** 2026-12-14  
**Project:** MTMK (repository root)
**Scope:** Full v2 model, preprocessing/cleaning, self-supervised pretraining, unconstrained teacher distillation, sequence post-processing, TFLite export, and side-by-side evaluation across all 12 tasks.

---

## 1. Intent and Why

MTMK v1 established the full public-data benchmark (12 tasks across 4 heads + 2 ECG auxiliary inputs, 20 verified datasets, frozen CCD v1 and pre-registered CCD v2 confirmation records). An audit of the v1 models and results revealed five concrete bottlenecks limiting accuracy, balanced accuracy, macro-F1, and selective risk (AURC):

1. **Unused Edge Headroom:** v1 `C` models use only 24.2k–66.0k of the 100k parameter budget and 0.02–0.70 ms of the 10 ms single-thread TFLite latency budget.
2. **ECG Layer-1 Aliasing & Unfiltered Drift:** `ECG12` and `ECG1` feed unfiltered waveforms (with DC offsets, <0.6 Hz respiratory baseline wander, and dead flatline leads) into a single `stride=8` linear convolution (`100 Hz -> 12.5 Hz`, 6.25 Hz Nyquist) before any nonlinearity, aliasing 10–25 Hz QRS morphology.
3. **Dead Dilations on Short Windows:** `E2`, `E2act`, and `E2multi` crop to `context_bins = 3` (`T = 3`) and run 4 TCN levels (`dilation = 1, 2, 4, 8`), leaving left taps in levels 1–3 multiplying pure zero-padding.
4. **Cohort-ID Mask Shortcut & Bias Shift:** Concatenating `[x, m]` into a dense `Conv1d` allows static channel-availability patterns to act as dataset-ID shortcuts in pooled cohorts (`E1multi`) and shifts pre-activation bias when unseen channel subsets appear (`PSGWatch`, `BIDSleep`, `ECG12 leadI`).
5. **No Pretraining, No Inter-Subject Baseline Conditioning, and Window-Independent Decoding:** Small tasks (`E2`, `E2multi`, `E1`) train from random initialization without leveraging open-licence physiological corpora; inter-subject resting offsets blur physiological states; and contiguous night/day trajectories (`E1`, `E1eeg`, `E1multi`, `E2cap`) are decoded window-by-window without transition continuity.

The goal of **MTMK v2 (Dual-Track, Approach C)** is to maximize deployable `<100k`-parameter edge model quality (accuracy, macro-F1, MAE, and AURC under missingness and external shift) while training an unconstrained `~400k–550k` teacher ensemble both as a privileged full-to-masked distillation source and as an explicit unconstrained upper-bound reference for the paper.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Dual-Track Models for All 12 Tasks:**
  - **Edge Student Track (`< 100,000` parameters, asserted):** `V2-Raw` (pretrained + v2 architecture + v2 recipe, no teacher) and `V2-Distill` (same `<100k` architecture distilled from the unconstrained full-input teacher).
  - **Unconstrained Teacher Track (`300,000–600,000` parameters):** `T-Unc` (and `T-Unc-Ens` across seeds where multi-seed exists), quantifying the exact edge-compression gap.
  - **Sequence Post-Processing Track:** `V2-Causal` (real-time forward HMM filter) and `V2-Seq` (offline forward-backward posterior marginal smoother) on contiguous natural-trajectory classification tasks (`E1`, `E1eeg`, `E1multi`, `E2cap`).
- **In-Graph Signal Cleaning & Physiological Conditioning:** Deterministic preprocessing built directly into `NetV2` and exported verbatim into `model.tflite` so the canonical `[1, T, C]` raw input contract (`configs/schema.json`) is preserved without external runtime scripts.
- **Leakage-Safe Self-Supervised Pretraining:** Masked channel + span reconstruction and cross-mask representation invariance on fold-training windows plus unit-compatible open-licence cohorts.
- **Full TFLite Export & Parity Check:** Export all 12 `V2-Distill` models (plus calibrated deferral score in one graph) to `artifacts/export_v2/<task>/{model.tflite, contract.json}` with PyTorch parity `< 2e-5` and median single-thread CPU latency `< 10 ms`.
- **Paired Side-by-Side Evaluation & Figures:** Paired subject-cluster bootstrap comparisons (`V2` ladder against frozen v1 `C` and `C-ens`) on identical out-of-fold windows, identical seeded missingness scenarios, external shift cohorts (`Sleep-EDF-ST`, `PSGWatch`, `BIDSleep`), and ECG confirmation benchmarks (`Georgia`, `Chapman/Ningbo`, `CinC 2011`, `Noise Holter`).

### Non-Goals
- Re-introducing the forbidden thyroid head (`configs/schema.json`).
- Product framing, clinical/diagnostic claims, or synthetic data presented as evaluation evidence.
- Cross-head pseudo-label chaining across disjoint subjects or incompatible unit groups (D12).

### Anti-Goals (Hard Red Lines)
- **Never overwrite or mutate any v1 or CCD v2 file:** `artifacts/processed/*.npz`, `artifacts/models/`, `artifacts/runs/`, `artifacts/export/`, `results/<task>.json`, `results/primary_family.json`, `results/ccd2/`, `results/ccd2_real/`, and `results/export.json` must remain byte-for-byte untouched.
- **Never leak held-out, external, or confirmation subjects** during scaling, flatline-threshold estimation, pretraining, teacher training, HMM fitting, or hyperparameter selection.
- **Never leak DREAMT data or weights** into open-licence tasks or git-tracked files (D28, D34); DREAMT is used only inside `E1multi`, and `artifacts/export_v2/E1multi/` stays git-ignored and local-only.

---

## 3. Approaches Considered

1. **Approach A — Recipe + Distillation + HMM Post-Processing on Existing v1 TCN:** Fast and simple, but leaves ECG `stride=8` aliasing, `E2` dead dilations, unfiltered ECG baseline wander, and `[x, m]` bias shift unfixed. Rejected.
2. **Approach B — `<100k` Edge Architecture + Self-Distillation + Post-Processing Only:** Fixes the backbone and adds distillation/HMM within `<100k` params, but lacks a stronger high-capacity teacher and cannot answer how much performance the `<100k` edge budget sacrifices relative to an unconstrained model.
3. **Approach C (Selected) — Full Dual-Track (`MTMK-v2 <100k` Edge + `~450k` Unconstrained Teacher Ceiling + Cleaning/Preprocessing + Open-Pool Pretraining + Sequence Post-Processing):** Combines modality-appropriate in-graph signal cleaning, open-licence cross-cohort masked pretraining, an unconstrained `~450k` multi-scale teacher (`T-Unc`), privileged full-to-masked distillation into a `<100k` TFLite student (`V2-Distill`), and causal/forward-backward sequence post-processing (`V2-Causal`, `V2-Seq`). Selected by the project owner.

---

## 4. Technical Architecture

### 4.1 In-Graph Signal Cleaning & Conditioning (`SignalConditioner` in `src/mtmk/models_v2.py`)
Every `NetV2` consumes raw `(values [B, T, C], mask [B, T, C])` (or scaled `Z` + `M` in normalized units, with raw `med, iqr` embedded for raw-input cleaning and export) so PyTorch and TFLite execute identical math:

- **Context Cropping:** If `crop` is defined (`E1*`: 24, `E2/E2act/E2multi`: 3, `E2cap`: 24), slice trailing `crop` steps (preserving D14 anti-position-leakage guarantee).
- **High-Rate Waveform Mode (`ECG12` `T=1000`, `ECG1` `T=900`):**
  1. **Fast Pooling Flatline / Stale Fault-to-Mask:** Per-channel consecutive-equality detector with window `flat_win` derived strictly from clean and quantised *training* subjects (`max(int(0.10 * T), ceil(p99.5_train) + 4)` — empirically ~116 samples on `ECG12`, ~92 on `ECG1`). Implemented via two parameter-free 1D `max_pool1d` operations (`MAX_POOL_2D` in TFLite) over `1.0 - eq` (`eq = (|v[:, 1:] - v[:, :-1]| <= 1e-6) & m[:, 1:] & m[:, :-1]`) so entire flatline/dead-lead spans set `m_clean = 0` in `<0.2 ms` per batch in both PyTorch and TFLite.
  2. **Fast Pooling Mask-Aware Baseline-Wander Detrending:** 81-sample (`0.81 s` at 100 Hz) symmetric moving-average baseline `b_t = avg_pool1d(v * m_clean, 81) / max(avg_pool1d(m_clean, 81), 1/81)` (`AVERAGE_POOL_2D` in TFLite) subtracted from `v`, removing DC electrode offsets and respiratory baseline wander without ringing across missing gaps.
  3. **Robust Scaling & Dual Waveform Views:** `z = clip((v - b_t) / iqr, -15, 15) * m_clean`, paired with rectified local energy `|z| * m_clean` (`2 * C` channels total, companion mask `[m_clean, m_clean]`).
- **Wearable Time-Series Mode (`E1*`, `E2*`, `E3`, `E4*`):**
  1. **Outlier-Safe Robust Scaling:** `z = clip(((v - med) / iqr), -12, 12) * m`.
  2. **Three Physiological Views (`3 * C` channels):**
     - Population-scaled level: `z1 = z * m`
     - Within-window baseline-free deviation: `z2 = (z - sum_t(z1) / max(sum_t(m), 1.0)) * m` (removes inter-subject resting HR/HRV/temp offset without cross-window position leakage)
     - Masked first-order dynamics: `dz_t = (z[:, t] - z[:, t-1]) * m[:, t] * m[:, t-1]` (`dz_0 = 0`, mask `m_dz = m[:, t] * m[:, t-1]`; exposes autonomic rate-of-change and marks `stale` spans with `dz = 0`).

### 4.2 Mask-Normalized Partial Convolution & Multi-Scale SE Backbone (`NetV2`)
All convolutions use standard dense `Conv1d` (no grouped dilated convs that break TFLite XNNPACK conversion):

1. **`PartialConv1d` Stem:** Computes `Conv1d_nobias(u * mu, W)` rescaled by `has_any / clamp(AvgConv1d(mu), min=1/max_scale)` plus bias `b`, multiplied by `has_any`. Missing channels do not shift activation scale, empty time steps stay `0.0`, and no unconstrained `W_m @ m` dataset-ID shortcut exists.
2. **Task-Matched Temporal Regimes (`MSBottleneckSEBlock`):**
   - Each block applies `1x1 Conv(H -> B)` (`B = H // 2`) -> splits `B` into two `B // 2` channels fed to parallel multi-scale `Conv1d(B // 2, B // 2)` branches (`k1`, `k2`, dilation `d`, optional stride) -> concatenate (`B`) -> `1x1 Conv(B -> H)` -> Squeeze-and-Excitation (`SE`, reduction 4) -> Dropout -> residual skip (with `1x1` strided conv on downsampling stages). Every Edge Student is asserted `< 100,000` parameters and every Unconstrained Teacher is asserted in `[300,000, 600,000]` parameters.
   - **ECG Regime (`ECG12`, `ECG1`):** Anti-aliased 2-step progressive downsampling: Stage 1 `PartialConv1d(k=9, stride=4)` (`100 Hz -> 25 Hz`, Nyquist `12.5 Hz`, preserving QRS slopes at 4x lower CPU cost than `stride=2`) -> Stage 2 `MSBottleneckSEBlock(stride=2, kernels=(5, 11))` (`25 Hz -> 12.5 Hz`) -> 3 dilated blocks (`d = 1, 2, 4`, kernels `(3, 7)`).
     - Edge Student: widths `(36, 64, 72)` (~72k–78k params).
     - Unconstrained Teacher: widths `(96, 160, 192)`, 4 dilated blocks (~430k–490k params).
   - **Short-Context Regime (`E2`, `E2act`, `E2multi` with `T_ctx = 3`):** Zero wasted `d >= 2` dilations. `PartialConv1d(k=2)` + 3 blocks with `d = 1`, kernels `(1, 3)` (`H = 72` Edge ~68k params; `H = 192` Teacher ~440k params).
   - **Sequence & Trend Regime (`E1*`, `E2cap` `T_ctx = 24`; `E3` `T = 30`; `E4*` `T = 168`):**
     - `E4 / E4fit`: Progressive `stride = 2 -> 2` (`168 -> 84 -> 42`) + 4 dilated blocks (`d = 1, 2, 4, 8`), plus an explicit **Causal Diurnal Persistence Skip** adding `w_24 * mean_obs_last24(z) + w_168 * mean_obs_168(z)` to the regression mean so the network predicts next-day residual change.
     - `E1*`, `E2cap`, `E3`: `stride = 1` + 4 dilated multi-scale blocks (`d = 1, 2, 4, 8`, kernels `(3, 5)`).
     - Edge Student: `H = 64` (~70k–86k params). Unconstrained Teacher: `H = 168` (~420k–510k params).
3. **Mask-Aware Triple Pooling Head:**
   - Concatenates `[h_last, h_masked_mean, h_masked_attn]` (`3 * H` features, masking out completely unobserved time steps) -> `Linear(3*H, H_head) -> ReLU -> Linear(H_head, out_dim)`.

### 4.3 Cross-Cohort Open-Licence Self-Supervised Pretraining (`src/mtmk/pretrain_v2.py`)
Pretrained backbones are fitted and cached **once per `(task, fold)`** (with file locking so multi-seed workers reuse the fold's pretrained Teacher and Student encoders):
- **Pretraining Corpus & Scaler Isolation:**
  - Fits a temporary `scaler_pre = RobustScaler.fit(X_pre)` on the pooled pretraining corpus so auxiliary channels absent from the target task (`0%` observed in `train_idx`, e.g., `skin_temp` in `E1` or `rhr` in `E2cap`) are properly scaled instead of clipping under `med=0, iqr=1`. Supervised training then fits `scaler_train = RobustScaler.fit(X[train_idx])` strictly on `train_idx` and loads only the pretrained conv/pooling backbone weights.
  - Context-length rule: auxiliary cohorts must have native observed `context_bins >= T_ctx` (so `T_ctx = 24` tasks `E1, E1multi, E2cap` never ingest 3-bin left-padded `E2*` windows; `T_ctx = 3` tasks `E2, E2multi, E2act` slice trailing 3 bins from 24-bin open-licence cohorts).
  - Assembles unlabeled windows `(X_pre, M_pre)` with **asserted zero overlap** with held-out/external/confirmation subjects and **asserted exclusion of `"dreamt"` rows whenever `task != "E1multi"`** (D28, D34):
    - `E1`: `E1 train_idx` + `wearanize` (filtered from `E1multi.npz` with `dataset == "wearanize"`) + `capture24` (`activity` slot).
    - `E1multi`: `E1multi train_idx` + `capture24` (`activity` slot).
    - `E2`, `E2multi`, `E2act`: task's `train_idx` + non-overlapping open-licence wrist cohorts (`ppg-dalia`, `wearanize`, `sleepaccel`, `hmc`, `capture24`, `E2multi` where subject-disjoint) mapped to shared physical-unit slots `("rmssd", "rhr", "skin_temp", "activity")`, trailing 3 bins.
    - `E2cap`: `E2cap train_idx` + `wearanize`, `sleepaccel`, `hmc` (`T_ctx = 24`, shared physical-unit slots).
    - `ECG1`: `ECG1 train_idx` + `PTB-XL train (folds 1-8)` Lead I and Lead II 9s crops.
    - `ECG12`, `E1eeg`, `E3`, `E4`, `E4fit`: fold's `train_idx`.
- **Pretraining Loss (Masked Reconstruction + Cross-Mask Feature Invariance):**
  - Mask 40% of available channels (down to 1 channel) + a 30% contiguous span within observed steps (`M_corrupt`).
  - Minimize masked Huber reconstruction error on dropped entries `(M_pre & ~M_corrupt)` via a temporary linear decoder + `0.5 * (1 - cosine_similarity(proj(pool(corrupt)), stopgrad(pool(clean))))`.
  - Run 8 pretraining epochs (6 for ECG pools, capped at 12,000 windows/epoch via seeded subsampling; `ECG1` supervised training also preserves D19's 1-segment-per-record-per-epoch `groups = td.record` sampling and `tc.patience` early stopping).

### 4.4 Dual-Track Supervised Training & Privileged Distillation (`src/mtmk/train_v2.py`)
Per `(task, fold, seed)`:
1. **Unconstrained Teacher (`T-Unc`, ~400k–550k params):**
   - Initialized from pretrained Teacher backbone.
   - Trained with AdamW + **Cosine Annealing LR** (`lr -> 0.02 * lr`), gradient clipping `2.0`, **EMA shadow weights** (`decay = 0.995`, evaluated alongside best checkpoint on `val_idx`), and moderate masking (`50% full`, `50%` drawn from `chan75/chan50/block`).
   - Mild label smoothing (`0.03`) for classification; masked Gaussian NLL + `0.1 * Huber` on mean for regression stability.
2. **Edge Baseline (`V2-Raw`, `< 100k` params, no teacher):**
   - Initialized from pretrained Student backbone.
   - Trained with Cosine LR + EMA under the **Full-Spectrum `1..C` Curriculum**: `full` (20%), `chan75/chan50/chan25` (30%), `rand_k` keeping `1..n_avail` channels uniformly including single-channel / `leadI` (25%), `block` (15%), and `stale_aug` synthetic freeze spans (10%).
3. **Privileged-Distilled Edge Model (`V2-Distill`, `< 100k` params — the exported TFLite model):**
   - Precomputes the mean prediction across the fold’s frozen `T-Unc` members on **uncorrupted full training windows `(X[train_idx], M[train_idx])`** once before the loop (zero per-batch teacher cost).
   - Trains under the Full-Spectrum `1..C` Curriculum minimizing `0.5 * L_task(student(masked), y) + 0.5 * L_KD(student(masked), teacher(full))` (`T_kd = 2.0` temperature KL against averaged teacher probabilities for classification; masked Gaussian KL against a moment-matched teacher ensemble plus mean Huber for regression), plus Cosine LR + EMA.
4. **Validation-Gated Post-Hoc Temperature & Mild Prior Calibration:**
   - Fit temperature `T_cal` on `val_idx` under curriculum draws.
   - Optional mild prior logit adjustment `tau in {0.0, 0.15, 0.30}` (`logits_adj = logits / T_cal - tau * log(pi_train)`): selected on `val_idx` ONLY if it improves `acc + 0.15 * macro_f1` without decreasing validation `acc` by more than `0.002` or worsening validation `aurc` (defaulting to `tau = 0.0` so accuracy and AURC are never sacrificed).

### 4.5 Sequence Post-Processing & Deferral Score (`src/mtmk/postproc_v2.py`)
1. **Time-Gap-Aware Hybrid HMM (`SeqPostProcessor`):**
   - Enabled on natural contiguous trajectory tasks: `SEQ_TASKS = ("E1", "E1eeg", "E1multi", "E2cap")`. (Disabled on single-window tasks `E3`, `ECG12`, record-averaged `ECG1`, regression `E4*`, and scripted-order lab sessions `E2/E2act/E2multi` so protocol boundary order can never leak per D14).
   - Estimates empirical 1-step transition matrix `A [K, K]` (Laplace smoothing `1.0`) and stationary prior `pi [K]` strictly from `train_idx` windows sorted by `(record, start)` where `round(dt / step_dt) == 1`. Initial state distribution at record start is always the stationary prior `pi` (never a boundary-start prior).
   - Across gaps `dt`, uses `A^m` where `m = clip(round(dt / step_dt), 1, 20)`.
   - Scaled emission likelihood `e_t(k) proportional to p_t(k)^gamma / pi_k^beta`, with `(gamma, beta)` chosen on `val_idx` from `{ (0.0, 0.0) [identity no-op], (0.5, 0.25), (0.75, 0.25), (0.75, 0.5), (1.0, 0.5), (1.0, 0.75) }` maximizing validation `acc - 0.5 * aurc`.
   - Outputs both **`V2-Causal`** (forward-only filtering `alpha_t`, real-time deployable) and **`V2-Seq`** (forward-backward marginal posteriors `gamma_t`, offline whole-night/day smoothing). Runs per fold inside `runner_v2.py` (including on `external`, with fold posteriors averaged in `aggregate_v2.py` matching `aggregate.py`), and recomputes `DeferralV2` on the smoothed posteriors.
2. **Strictly Positive Shift-Aware Deferral Score (`DeferralV2`):**
   - Post-cleaning normalized coverage `obs_frac = clip(mean(m_clean) / max(mean(scaler_observed), 1/C), 1e-4, 1.0)` over the cropped window `[T_ctx, C]` (so dead/flatline leads cleaned by `SignalConditioner` automatically lower `obs_frac` inside `model.tflite`).
   - Classification base confidence: `s_base = 0.5 * max(p_cal) + 0.5 * (1 - H(p_cal) / log(K))` in `(0, 1]`.
   - Regression base confidence: strictly positive `s_base = exp(-mean_slots(0.5 * logvar))` in `(0, inf)` (avoiding sign inversion when `logvar > 0`).
   - `defer_score = s_base * (obs_frac ^ lambda_cov)` where `lambda_cov in {0.0, 0.15, 0.30}` is selected on `val_idx` AURC (`0.0` = pure output uncertainty). Exported verbatim inside `model.tflite`!

---

## 5. Evaluation, Confirmation, TFLite Export, and Deliverables

- **Confirmation Evaluation (`v2-confirm`):** Scores the frozen 4096-window scenario draws in inference batches of at most 128 windows (`workers = 1` on `ecg-arrhythmia` to stay `< 4.5 GB` RAM) across the two distinct confirmation benchmarks without modifying frozen `results/ccd2/` or `results/ccd2_real/`:
  1. **Diagnostic Selective Risk under Shift & Faults (`Georgia`, `Chapman/Ningbo` on `ECG12`):** Evaluates `V2-Distill` and `V2-Ens` across `("full", "block", "stale", "leadI", "mix", "heldout_mix")` paired against frozen v1 `C` and `CCD2` (`AURC` and `acc`).
  2. **Human-Graded Real Sensor-Fault Ranking (`CinC 2011` on `ECG12`, `Noise Holter` on `ECG1`):** Evaluates fault-ranking `AUROC` of `-defer_score` (and `V2-P(noisy)` on `Noise Holter`) across `all` and `complete` subsets against frozen `C` and `CCD2`, explicitly labeled as a post-hoc v2 benchmark comparison.

- **New Modules (clean separation from frozen v1):**
  - `src/mtmk/models_v2.py` — `SignalConditioner`, `PartialConv1d`, `MSBottleneckSEBlock`, `NetV2`, edge/teacher presets, flatline threshold fitter.
  - `src/mtmk/pretrain_v2.py` — leakage-checked cross-cohort open-licence corpus builder & masked reconstruction + invariance pretrainer.
  - `src/mtmk/train_v2.py` — `1..C` + `stale_aug` curriculum, Cosine+EMA trainer, privileged full-to-masked KD trainer, validation-gated calibration.
  - `src/mtmk/postproc_v2.py` — time-gap-aware causal/forward-backward HMM & `DeferralV2`.
  - `src/mtmk/runner_v2.py` — per `(task, fold, seed)` orchestrator saving `artifacts/models_v2/` and `artifacts/runs_v2/`, paired on identical `(Xs, Ms)` draws as v1.
  - `src/mtmk/aggregate_v2.py` — pools out-of-fold & external predictions, loads frozen v1 `C` and `C-ens` runs for paired subject-cluster bootstrap CIs (`V2-Distill - C`, `V2-Seq - C`, `V2-Distill - C-ens`, `T-Unc - V2-Distill`), plus evaluates frozen `V2` `ECG12` and `ECG1` models on confirmation sets (`Georgia`, `Chapman/Ningbo`, `CinC 2011`, `Noise Holter`) into `results/v2/`.
  - `src/mtmk/export_v2.py` — builds full `tf.Module` (including `SignalConditioner`, `PartialConv1d`, multi-scale SE blocks, residual skip, calibration, and `DeferralV2`), converts all 12 tasks to `artifacts/export_v2/<task>/model.tflite`, asserts PyTorch parity and `<100k` params, measures single-thread latency into `results/v2/export.json`.
  - `src/mtmk/report_v2.py` & `src/mtmk/plots.py` — renders `docs/RESULTS_V2_TABLES.md` and 4 new figures in `docs/figures/`.
  - CLI commands in `src/mtmk/cli.py`: `v2-run`, `v2-aggregate`, `v2-export`, `v2-confirm`, `v2-report`, `v2-all`.
