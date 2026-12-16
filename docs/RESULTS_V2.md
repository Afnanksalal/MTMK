# MTMK v2 dual-track results

Evaluated 12 of 12 configured tasks.

Models use deterministic signal cleaning, masked pretraining, and privileged distillation.
Each student learns from the high-capacity teachers trained on its fold's training subjects.
These retrospective comparisons use the frozen v1 evaluation windows and missingness draws.
Intervals are paired 95% subject-cluster bootstrap intervals. Comparisons are exploratory.
See [methods](METHODS.md) and [full tables](RESULTS_V2_TABLES.md).

## Performance on the held-out folds

| Task | Metric | Frozen C | Edge baseline | Distilled edge | Teacher | Distilled − C (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| E2 | acc | 0.880 | 0.899 | 0.900 | 0.875 | +0.020 [+0.000, +0.040] |
| E2act | acc | 0.981 | 0.982 | 0.979 | 0.980 | -0.002 [-0.007, +0.003] |
| E2multi | acc | 0.747 | 0.764 | 0.763 | 0.749 | +0.016 [-0.007, +0.039] |
| E3 | acc | 0.637 | 0.641 | 0.641 | 0.639 | +0.003 [-0.001, +0.008] |
| E2cap | acc | 0.851 | 0.862 | 0.862 | 0.856 | +0.011 [+0.004, +0.018] |
| E4fit | mae | 0.241 | 0.222 | 0.221 | 0.218 | -0.020 [-0.026, -0.014] |
| E4 | mae | 0.151 | 0.149 | 0.149 | 0.149 | -0.002 [-0.002, -0.001] |
| E1 | acc | 0.582 | 0.606 | 0.614 | 0.598 | +0.031 [+0.021, +0.042] |
| E1eeg | acc | 0.824 | 0.826 | 0.826 | 0.826 | +0.002 [-0.008, +0.011] |
| E1multi | acc | 0.621 | 0.637 | 0.643 | 0.628 | +0.021 [+0.016, +0.027] |
| ECG1 | acc | 0.746 | 0.748 | 0.748 | 0.759 | +0.003 [-0.004, +0.009] |
| ECG12 | acc | 0.833 | 0.856 | 0.857 | 0.845 | +0.024 [+0.015, +0.033] |

## Selective prediction

| Task | Full input ΔAURC | Block missingness ΔAURC |
|---|---:|---:|
| E2 | -0.010 [-0.022, +0.003] | -0.011 [-0.024, +0.000] |
| E2act | +0.000 [-0.000, +0.001] | -0.000 [-0.005, +0.003] |
| E2multi | -0.021 [-0.040, -0.004] | -0.058 [-0.082, -0.035] |
| E3 | +0.000 [-0.007, +0.008] | +0.005 [-0.002, +0.012] |
| E2cap | -0.003 [-0.007, -0.001] | -0.010 [-0.014, -0.007] |
| E4fit | -0.026 [-0.036, -0.018] | -0.029 [-0.040, -0.018] |
| E4 | -0.006 [-0.008, -0.005] | -0.009 [-0.011, -0.007] |
| E1 | -0.040 [-0.056, -0.025] | -0.044 [-0.059, -0.029] |
| E1eeg | -0.003 [-0.009, +0.004] | -0.003 [-0.010, +0.003] |
| E1multi | -0.023 [-0.031, -0.016] | -0.025 [-0.032, -0.017] |
| ECG1 | -0.007 [-0.012, -0.002] | -0.011 [-0.016, -0.007] |
| ECG12 | -0.013 [-0.017, -0.010] | -0.014 [-0.018, -0.011] |

Negative differences indicate lower selective risk.

## External cohorts

| Task | Cohort | Frozen C accuracy | Distilled accuracy | Distilled balanced accuracy | Distilled AURC |
|---|---|---:|---:|---:|---:|
| E1eeg | sleep-edfx-st | 0.838 | 0.825 | 0.791 | 0.062 |
| E1multi | bidsleep | 0.560 | 0.588 | 0.439 | 0.325 |
| E1multi | psgwatch | 0.629 | 0.644 | 0.351 | 0.283 |

## Edge exports

| Task | Parameters | KiB | Median / p95, ms (one CPU thread) |
|---|---:|---:|---:|
| E2 | 54,411 | 247.6 | 0.039 / 0.046 |
| E2act | 54,411 | 246.6 | 0.038 / 0.051 |
| E2multi | 54,411 | 247.6 | 0.038 / 0.046 |
| E3 | 51,875 | 238.2 | 0.088 / 0.104 |
| E2cap | 55,677 | 253.6 | 0.090 / 0.109 |
| E4 | 73,362 | 330.7 | 0.387 / 0.437 |
| E1 | 56,289 | 256.2 | 0.086 / 0.104 |
| E1eeg | 56,289 | 256.0 | 0.086 / 0.101 |
| E1multi | 56,289 | 256.0 | 0.087 / 0.101 |
| ECG1 | 65,427 | 296.6 | 0.896 / 0.989 |
| ECG12 | 73,217 | 328.1 | 1.251 / 1.346 |
| E4fit | 73,362 | 330.7 | 0.301 / 0.435 |

The E1multi export is local under D34.

## Int8 PTQ (fold 0 bake-off)

Calibrated int8 on all 12 V2-Distill exports; **keep int8 only for OK/soft tasks, float32 for the rest** (D39). Numbers: [ptq_int8.json](../results/v2/ptq_int8.json). Write-up: [research/ptq_int8.md](research/ptq_int8.md).

**Keep int8:** lab stress (E2), free-living behaviour (E2cap), HbA1c risk (E3), next-day wearable trends (E4, soft). **Stay float32:** sleep heads, E2act/E2multi, both ECG, E4fit.

| Task | Id | Metric | Float32 | Int8 PTQ | Δ | Keep |
|---|---|---|---:|---:|---:|---|
| Lab stress detection | E2 | acc | 0.827 | 0.832 | +0.5 pp | int8 |
| Free-living behaviour | E2cap | acc | 0.858 | 0.855 | −0.3 pp | int8 |
| HbA1c risk from activity | E3 | acc | 0.644 | 0.644 | 0.0 pp | int8 |
| Next-day wearable trends | E4 | mae | 0.911 | 0.961 | +0.050 | int8 (soft) |

![Int8 PTQ quality change across all 12 tasks](figures/v2_int8_comparison.png)

## ECG confirmation

The [confirmation results](../results/v2/confirmation.json) cover diagnostic readout errors under simulated faults and alignment of deferral scores with real sensor-fault grades. These are retrospective comparisons on the CCD cohorts.

## Figures

- [Accuracy change histogram](figures/v2_accuracy_histogram.png)
- [Paired accuracy differences](figures/v2_vs_v1_accuracy.png)
- [Distillation and sequence decoding](figures/v2_ablation_ladder.png)
- [Selective-risk differences](figures/v2_aurc_gain.png)
- [Teacher and edge model comparison](figures/v2_teacher_edge_gap.png)
- [Edge params, size, and latency by task](figures/v2_edge_specs.png)
- [Edge budgets rolled up by MoE group](figures/v2_edge_by_group.png)
- [Full-coverage accuracy / MAE by MoE group](figures/v2_accuracy_by_group.png)
- [Int8 PTQ bake-off (all 12 tasks)](figures/v2_int8_comparison.png)
