# Defense-Bulletproof Diagnostics, Ablations, & Statistical Tables


## 1. Patch 1 — Generic No-Group TTA & Co-RAPL-Distill1 Ablations (3 Seeds, Sessions 4–6, Holm + FDR vs `gtp_rcr_corapl_distill1`)

| Method | Seeds | Acc (%) | Δ vs `gtp_rcr_corapl_distill1` (pp) | 95% CI (pp) | Improved | Raw p | Holm p | BH-FDR q | Min Δ (pp) |
|---|---|---|---|---|---|---|---|---|---|
| `gtp_rcr_full_raw` | 3 | 63.13 ± 7.35 | -9.05 | [-11.71, -6.55] | 1/28 | 1.49e-08 | 1.79e-07 | 8.94e-08 | -27.89 |
| `gtp_rcr_full_adabn` | 3 | 61.44 ± 7.49 | -10.74 | [-14.15, -7.57] | 1/28 | 1.49e-08 | 1.79e-07 | 8.94e-08 | -32.25 |
| `gtp_tta_tent` | 3 | 61.54 ± 9.56 | -10.64 | [-14.32, -7.33] | 1/28 | 1.04e-07 | 8.34e-07 | 2.5e-07 | -41.23 |
| `gtp_tta_shot` | 3 | 59.07 ± 12.56 | -13.12 | [-17.65, -9.19] | 1/28 | 2.24e-08 | 2.24e-07 | 8.94e-08 | -51.18 |
| `gtp_tta_single_pl` | 3 | 63.95 ± 8.92 | -8.23 | [-10.65, -6.06] | 1/28 | 3.73e-08 | 3.35e-07 | 1.12e-07 | -28.77 |
| `gtp_ablate_no_ema` | 3 | 72.12 ± 9.73 | -0.06 | [-0.37, +0.24] | 12/28 | 0.442 | 0.748 | 0.442 | -2.50 |
| `gtp_ablate_no_grp_kd` | 3 | 71.62 ± 9.41 | -0.56 | [-0.92, -0.18] | 5/28 | 0.0118 | 0.071 | 0.0203 | -2.45 |
| `gtp_ablate_top1` | 3 | 71.09 ± 10.62 | -1.09 | [-2.48, -0.19] | 8/28 | 0.0146 | 0.073 | 0.0219 | -16.19 |
| `gtp_rcr_corapl_distill1` | 3 | 72.18 ± 9.86 | — | — | — | — | — | — | — |
| `gtp_ablate_top5` | 3 | 71.97 ± 9.78 | -0.22 | [-0.59, +0.12] | 9/28 | 0.0946 | 0.284 | 0.113 | -3.59 |
| `gtp_ablate_top9` | 3 | 71.90 ± 9.79 | -0.28 | [-0.69, +0.08] | 8/28 | 0.0505 | 0.202 | 0.0673 | -3.89 |
| `gtp_ablate_q25` | 3 | 71.35 ± 9.67 | -0.83 | [-1.35, -0.36] | 5/28 | 0.0056 | 0.0392 | 0.0112 | -4.61 |
| `gtp_ablate_q45` | 3 | 72.27 ± 9.88 | +0.09 | [-0.15, +0.31] | 17/28 | 0.374 | 0.748 | 0.408 | -1.71 |


### Patch 1 vs Zero-Shot `gtp_rcr_full_raw` (Holm + FDR)

| Method | Seeds | Acc (%) | Δ vs `gtp_rcr_full_raw` (pp) | 95% CI (pp) | Improved | Raw p | Holm p | BH-FDR q | Min Δ (pp) |
|---|---|---|---|---|---|---|---|---|---|
| `gtp_rcr_full_raw` | 3 | 63.13 ± 7.35 | — | — | — | — | — | — | — |
| `gtp_rcr_full_adabn` | 3 | 61.44 ± 7.49 | -1.69 | [-2.89, -0.59] | 9/28 | 0.0118 | 0.0474 | 0.0296 | -8.34 |
| `gtp_tta_tent` | 3 | 61.54 ± 9.56 | -1.59 | [-3.62, +0.32] | 11/28 | 0.131 | 0.263 | 0.164 | -13.33 |
| `gtp_tta_shot` | 3 | 59.07 ± 12.56 | -4.07 | [-7.68, -0.57] | 8/28 | 0.0298 | 0.0895 | 0.0497 | -23.29 |
| `gtp_tta_single_pl` | 3 | 63.95 ± 8.92 | +0.82 | [-0.94, +2.72] | 12/28 | 0.745 | 0.745 | 0.745 | -6.07 |
| `gtp_rcr_corapl_distill1` | 3 | 72.18 ± 9.86 | +9.05 | [+6.55, +11.71] | 27/28 | 1.49e-08 | 7.45e-08 | 7.45e-08 | -0.37 |


## 2. Patch 2 — Class-Imbalanced Free-Spelling Robustness (3 Seeds, Balanced Sessions 4–6 Test, Holm + FDR vs `gtp_rcr_corapl_distill1`)

| Method | Seeds | Acc (%) | Δ vs `gtp_rcr_corapl_distill1` (pp) | 95% CI (pp) | Improved | Raw p | Holm p | BH-FDR q | Min Δ (pp) |
|---|---|---|---|---|---|---|---|---|---|
| `gtp_rcr_full_raw` | 3 | 63.13 ± 7.35 | -9.05 | [-11.71, -6.55] | 1/28 | 1.49e-08 | 8.94e-08 | 8.94e-08 | -27.89 |
| `gtp_rcr_corapl_distill1` | 3 | 72.18 ± 9.86 | — | — | — | — | — | — | — |
| `gtp_bal_conf` | 3 | 71.97 ± 9.80 | -0.21 | [-0.51, +0.09] | 9/28 | 0.0926 | 0.0926 | 0.0926 | -1.90 |
| `gtp_imbal60_sym` | 3 | 70.70 ± 9.62 | -1.48 | [-2.52, -0.69] | 5/28 | 0.000716 | 0.00286 | 0.00143 | -11.86 |
| `gtp_imbal60_conf` | 3 | 71.13 ± 10.01 | -1.05 | [-1.92, -0.41] | 5/28 | 0.00344 | 0.00688 | 0.00413 | -9.66 |
| `gtp_imbal70_sym` | 3 | 68.83 ± 9.17 | -3.36 | [-4.45, -2.30] | 3/28 | 1.26e-06 | 6.3e-06 | 3.78e-06 | -8.17 |
| `gtp_imbal70_conf` | 3 | 70.22 ± 10.26 | -1.96 | [-2.98, -1.01] | 6/28 | 0.00165 | 0.00494 | 0.00247 | -7.83 |


## 3A. Patch 3 — Upgraded Causal Online Streaming Sessions 4–6 Slice (3 Seeds, Holm + FDR vs `gtp_rcr_corapl_distill1`)

| Method | Seeds | Acc (%) | Δ vs `gtp_rcr_corapl_distill1` (pp) | 95% CI (pp) | Improved | Raw p | Holm p | BH-FDR q | Min Δ (pp) |
|---|---|---|---|---|---|---|---|---|---|
| `gtp_rcr_full_raw` | 3 | 63.13 ± 7.35 | -9.05 | [-11.71, -6.55] | 1/28 | 1.49e-08 | 5.96e-08 | 5.96e-08 | -27.89 |
| `rcr_top3_rapl` | 3 | 69.81 ± 9.97 | -2.37 | [-2.96, -1.80] | 1/28 | 7.45e-08 | 2.24e-07 | 1.49e-07 | -6.18 |
| `gtp_online_s46` | 3 | 69.88 ± 9.74 | -2.30 | [-3.41, -1.31] | 5/28 | 9.32e-05 | 0.000186 | 0.000124 | -11.90 |
| `gtp_online_v2_s46` | 3 | 71.74 ± 9.94 | -0.44 | [-1.27, +0.20] | 11/28 | 0.374 | 0.374 | 0.374 | -9.19 |
| `gtp_rcr_corapl_distill1` | 3 | 72.18 ± 9.86 | — | — | — | — | — | — | — |


## 3B. Patch 3 — Full 6-Session 96-Char Causal Online Streaming (3 Seeds, Holm + FDR vs `eegnet_tp_loso`)

| Method | Seeds | Acc (%) | Δ vs `eegnet_tp_loso` (pp) | 95% CI (pp) | Improved | Raw p | Holm p | BH-FDR q | Min Δ (pp) |
|---|---|---|---|---|---|---|---|---|---|
| `eegnet_tp_loso` | 3 | 63.15 ± 7.86 | — | — | — | — | — | — | — |
| `gtp_online_stream` | 3 | 68.60 ± 9.37 | +5.44 | [+3.75, +7.31] | 26/28 | 1.86e-07 | 1.86e-07 | 1.86e-07 | -1.80 |
| `gtp_online_v2_stream` | 3 | 70.32 ± 9.52 | +7.17 | [+5.19, +9.32] | 27/28 | 1.49e-08 | 2.98e-08 | 2.98e-08 | -0.08 |


## 4A. Artifact Rejection Audit Across All 28 Subjects (80,640 Raw Trials)

- Total raw trials: `80640` | Rejected: `19` (`0.024%`)
- Per-subject rejection rate: **0.02% ± 0.06%** (median `0.00%`, range `0.00%` – `0.31%`, max Sub09)


## 4B. Model Complexity & Single-Trial Inference Latency Benchmark (C=21, T=58)

| Model | Params | MACs / Trial | CPU Latency (ms) | GPU Latency (ms) |
|---|---|---|---|---|
| DCPM (4-context template, CPU) | 3,288 | 8,700 | 0.180 | — |
| xDAWN + Tangent-Space LR (CPU) | 304 | 24,592 | 0.350 | — |
| EEGNet (pool2=8, 1×) | 1,218 | 338,496 | 0.485 | 0.630 |
| EEGNet@tp / FPD-tp / CVCD5 (pool2=2, 1×) | 1,410 | 338,688 | 0.493 | 0.662 |
| Co-RAPL Top-3 Ensemble (3× EEGNet@tp) | 4,230 | 1,016,064 | 1.591 | 2.213 |
| Co-RAPL-Distill1 (1× EEGNet@tp) | 1,410 | 338,688 | 0.518 | 0.638 |
| ShallowConvNet (1×) | 13,202 | 1,111,536 | 0.300 | 0.397 |
| EEGConformer (1×) | 21,922 | 1,286,208 | 0.779 | 1.520 |


## 4C. Failure-Case Neurophysiological Error Analysis (n = 28 Subjects)

| Group | Subjects | Ch1 Acc (%) | Ch2 Adapt Acc (%) | N200 Diff Amp (µV) | Single-Trial SNR (dB) | N200 Leadfield Cos | Occipital α Share (%) |
|---|---|---|---|---|---|---|---|
| **Bottom-5 (Low-SNR)** | [5, 16, 14, 17, 3] | 63.45 | 57.79 | 0.509 | -53.77 | 0.301 | 18.68 |
| **Top-5 (High-SNR)** | [11, 19, 15, 2, 18] | 88.74 | 86.59 | 2.167 | -13.98 | 0.850 | 15.08 |


### Physiological Biomarker Correlations Across All 28 Subjects
| Target Metric | Biomarker | Pearson r | p | Spearman ρ | p_s |
|---|---|---|---|---|---|
| `acc_ch1` | `n200_amp_uV` | +0.840 | 2.23e-08 | +0.817 | 1.12e-07 |
| `acc_ch1` | `snr_db` | +0.634 | 0.000292 | +0.660 | 0.000132 |
| `acc_ch1` | `topo_cos` | +0.426 | 0.0238 | +0.392 | 0.0392 |
| `acc_ch1` | `alpha_rel_pct` | -0.156 | 0.427 | -0.190 | 0.332 |
| `acc_ch2_zs` | `n200_amp_uV` | +0.653 | 0.000164 | +0.719 | 1.65e-05 |
| `acc_ch2_zs` | `snr_db` | +0.509 | 0.00562 | +0.484 | 0.00909 |
| `acc_ch2_zs` | `topo_cos` | +0.492 | 0.00788 | +0.523 | 0.00431 |
| `acc_ch2_zs` | `alpha_rel_pct` | -0.020 | 0.92 | +0.146 | 0.46 |
| `acc_ch2_adapt` | `n200_amp_uV` | +0.861 | 4.24e-09 | +0.880 | 6.74e-10 |
| `acc_ch2_adapt` | `snr_db` | +0.621 | 0.000426 | +0.631 | 0.000322 |
| `acc_ch2_adapt` | `topo_cos` | +0.470 | 0.0115 | +0.499 | 0.00686 |
| `acc_ch2_adapt` | `alpha_rel_pct` | -0.101 | 0.608 | -0.115 | 0.56 |


## 5A. Unified Chapter 1 Character-Level Accuracy & Wolpaw ITR (All Baselines & Proposed, R = 1, 2, 6)

| Method | R=1 Acc / ITR | R=2 Acc / ITR | R=6 Acc / ITR |
|---|---|---|---|
| `dcpm` | 28.05% / 18.16 | 38.06% / 19.42 | 57.03% / 15.08 |
| `dcpm_paper` | 29.28% / 19.45 | 38.54% / 19.70 | 57.22% / 15.16 |
| `xdawn_tslr` | 21.17% / 12.00 | 28.50% / 12.95 | 44.46% / 10.45 |
| `shallowconvnet` | 22.22% / 14.15 | 29.07% / 14.34 | 43.11% / 10.96 |
| `eegnet` | 31.25% / 21.34 | 42.00% / 22.50 | 62.66% / 17.29 |
| `eegconformer` | 31.04% / 21.33 | 42.08% / 22.60 | 62.91% / 17.49 |
| `conformer_fpd` | 32.28% / 22.52 | 44.21% / 24.17 | 63.93% / 17.85 |
| `eegnet@tp` | 33.63% / 24.11 | 45.47% / 25.20 | 66.21% / 18.79 |
| `fpd_tp` | 34.78% / 25.33 | 45.81% / 25.62 | 66.77% / 19.02 |
| `red_tp@ft_cal1` | 30.59% / 20.89 | 40.05% / 21.20 | 60.01% / 16.41 |
| `red_tp@ft_cal2` | 32.09% / 22.45 | 42.71% / 22.95 | 64.14% / 17.96 |
| `red_tp@ft` | 33.54% / 24.00 | 45.65% / 25.42 | 67.31% / 19.22 |
| `eegnet_cvcd5_tp` | 34.44% / 25.02 | 45.93% / 25.59 | 67.82% / 19.47 |


### Chapter 1 Bayesian Dynamic Stopping (Key Baselines & Proposed)

| Method | Thr 0.60 Acc / R / ITR | Thr 0.70 Acc / R / ITR | Thr 0.80 Acc / R / ITR |
|---|---|---|---|
| `dcpm_paper` | 36.12% / 1.70 / **21.26** | 40.48% / 2.07 / **22.79** | 44.12% / 2.55 / **23.04** |
| `eegnet` | 59.04% / 4.40 / **24.59** | 60.95% / 4.75 / **24.00** | 61.82% / 5.05 / **22.86** |
| `eegconformer` | 51.20% / 3.33 / **25.41** | 54.79% / 3.76 / **25.45** | 57.79% / 4.20 / **24.86** |
| `conformer_fpd` | 54.87% / 3.58 / **26.63** | 58.15% / 3.98 / **26.41** | 60.70% / 4.38 / **25.69** |
| `eegnet@tp` | 59.76% / 3.88 / **27.86** | 62.39% / 4.28 / **27.19** | 64.45% / 4.64 / **26.44** |
| `fpd_tp` | 62.15% / 4.20 / **27.65** | 64.27% / 4.55 / **27.01** | 65.45% / 4.89 / **25.80** |
| `red_tp@ft_cal2` | 57.48% / 4.02 / **25.74** | 60.44% / 4.41 / **25.59** | 62.39% / 4.76 / **24.80** |
| `eegnet_cvcd5_tp` | 61.45% / 3.92 / **28.48** | 64.27% / 4.31 / **27.97** | 66.31% / 4.68 / **27.26** |


## 5B. Unified Chapter 2 Label-Free Character-Level Accuracy & Wolpaw ITR (Sessions 4–6, R = 1, 2, 6)

| Method | R=1 Acc / ITR | R=2 Acc / ITR | R=6 Acc / ITR |
|---|---|---|---|
| `rcr_full` | 14.21% / 5.84 | 17.11% / 5.50 | 27.93% / 5.38 |
| `gtp_rcr_full_raw` | 15.00% / 6.58 | 19.07% / 6.77 | 30.06% / 6.09 |
| `gtp_tta_tent` | 15.05% / 7.07 | 18.50% / 6.90 | 26.36% / 5.35 |
| `gtp_tta_shot` | 14.46% / 7.35 | 14.46% / 5.10 | 23.34% / 4.80 |
| `gtp_tta_single_pl` | 18.70% / 10.16 | 20.54% / 8.13 | 31.87% / 6.83 |
| `rcr_top3_rapl` | 25.42% / 15.75 | 31.65% / 15.02 | 47.10% / 11.80 |
| `conformer_full_raw` | 13.39% / 5.94 | 16.15% / 5.81 | 24.55% / 5.08 |
| `conformer_corapl_distill1` | 26.41% / 17.35 | 34.00% / 16.66 | 50.74% / 12.88 |
| `gtp_online_s46` | 25.25% / 15.98 | 33.04% / 16.18 | 48.46% / 12.16 |
| `gtp_online_v2_s46` | 28.27% / 19.08 | 37.72% / 19.77 | 53.15% / 13.99 |
| `gtp_rcr_corapl_distill1` | 30.21% / 20.78 | 38.76% / 20.47 | 55.38% / 14.74 |


## 5C. Holm-Bonferroni & BH-FDR Corrected Headline Comparisons (Chapter 1 Within-Subject)

| Method | Seeds | Acc (%) | Δ vs `eegnet@tp` (pp) | 95% CI (pp) | Improved | Raw p | Holm p | BH-FDR q | Min Δ (pp) |
|---|---|---|---|---|---|---|---|---|---|
| `dcpm` | 1 | 72.57 ± 9.34 | -3.20 | [-3.68, -2.74] | 0/28 | 7.45e-09 | 7.45e-08 | 1.49e-08 | -6.17 |
| `dcpm_paper` | 1 | 73.15 ± 9.11 | -2.62 | [-3.07, -2.16] | 1/28 | 1.49e-08 | 7.45e-08 | 2.48e-08 | -4.95 |
| `xdawn_tslr` | 1 | 68.25 ± 8.78 | -7.51 | [-8.97, -6.11] | 0/28 | 7.45e-09 | 7.45e-08 | 1.49e-08 | -16.52 |
| `shallowconvnet` | 3 | 67.05 ± 11.87 | -8.72 | [-10.33, -7.19] | 0/28 | 7.45e-09 | 7.45e-08 | 1.49e-08 | -18.03 |
| `eegnet` | 3 | 74.48 ± 8.52 | -1.28 | [-1.47, -1.08] | 0/28 | 7.45e-09 | 7.45e-08 | 1.49e-08 | -2.61 |
| `eegconformer` | 3 | 74.32 ± 8.82 | -1.44 | [-1.69, -1.21] | 0/28 | 7.45e-09 | 7.45e-08 | 1.49e-08 | -3.01 |
| `conformer_fpd` | 3 | 75.05 ± 8.37 | -0.71 | [-0.86, -0.55] | 2/28 | 7.45e-08 | 2.98e-07 | 1.06e-07 | -1.63 |
| `eegnet@tp` | 3 | 75.76 ± 8.43 | — | — | — | — | — | — | — |
| `fpd_tp` | 3 | 75.94 ± 8.45 | +0.18 | [+0.08, +0.29] | 20/28 | 0.0056 | 0.0112 | 0.00623 | -0.22 |
| `red_tp` | 3 | 75.92 ± 8.39 | +0.16 | [+0.05, +0.27] | 17/28 | 0.00881 | 0.0112 | 0.00881 | -0.46 |
| `eegnet_cvcd5_tp` | 3 | 76.05 ± 8.37 | +0.29 | [+0.16, +0.42] | 21/28 | 0.000541 | 0.00162 | 0.000676 | -0.36 |
