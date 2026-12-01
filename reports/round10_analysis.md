# Round 10 analysis: calibration efficiency (1–4 own training sessions)

**Data:** committed in `76e86a74` (`results/{eegnet,eegnet@ft,red_selfteacher,red_selfteacher@ft}@cal{1,2,3}/within/` plus the 4-session runs).
**Setup:** within-subject leave-one-session-out, 168 folds × 3 seeds per condition (all 2,016 fold-seeds per method family complete). Validation and test sessions are identical across `n = 1, 2, 3, 4` training sessions (`aved.data.limit_train_sessions`).

## 1. Single-trial accuracy across calibration budgets

| Own sessions `n` | `eegnet` (%) | `eegnet@ft` (%) | `red` (`selfteacher`) (%) | `red@ft` (%) | RED − EEGNet (pp) | FT − EEGNet (pp) | RED@ft − EEGNet@ft (pp) | Combined RED@ft − EEGNet (pp) |
|---|---|---|---|---|---|---|---|---|
| **1** (~480 trials) | 69.41 | 71.54 | 71.56 | **72.53** | **+2.14** [1.87, 2.43] (28/28, $p=7.5\times 10^{-9}$) | **+2.13** [1.61, 2.70] (28/28) | **+0.99** [0.75, 1.21] (25/28) | **+3.12** [2.70, 3.58] (**28/28**, $p=7.5\times 10^{-9}$) |
| **2** (~960 trials) | 72.65 | 73.27 | 73.78 | **74.14** | **+1.13** [0.90, 1.37] (28/28, $p=7.5\times 10^{-9}$) | +0.62 [0.34, 0.93] (24/28) | **+0.87** [0.64, 1.10] (26/28) | **+1.49** [1.28, 1.71] (**28/28**, $p=7.5\times 10^{-9}$) |
| **3** (~1,440 trials) | 74.02 | 74.33 | 74.85 | **75.12** | **+0.84** [0.66, 1.02] (27/28, $p=1.5\times 10^{-8}$) | +0.31 [0.10, 0.54] (18/28) | **+0.79** [0.60, 1.01] (26/28) | **+1.11** [0.93, 1.29] (**28/28**, $p=7.5\times 10^{-9}$) |
| **4** (~1,920 trials) | 74.48 | 74.77 | 75.30 | **75.49** | **+0.81** [0.67, 0.95] (26/28, $p=3.7\times 10^{-8}$) | +0.29 [0.14, 0.45] (18/28) | **+0.72** [0.55, 0.89] (26/28) | **+1.01** [0.86, 1.17] (**28/28**, $p=7.5\times 10^{-9}$) |

## 2. Character-level accuracy and ITR (32-character speller)

| Own sessions `n` | Method | Char acc @ R=2 (%) | Peak ITR @ R=2 (bits/min) | Char acc @ R=6 (%) |
|---|---|---|---|---|
| **1** | `eegnet@cal1` | 31.16 | 14.58 | 47.56 |
| **1** | `eegnet@ft_cal1` | 34.92 | 17.12 | 53.11 |
| **1** | `red_selfteacher@cal1` | 35.65 | 17.67 | 53.15 |
| **1** | **`red_selfteacher@ft_cal1`** | **37.36** (+6.20 pp) | **18.96** (+4.38 bpm) | **56.34** (+8.78 pp) |
| **2** | `eegnet@cal2` | 37.40 | 18.96 | 57.19 |
| **2** | **`red_selfteacher@ft_cal2`** | **41.62** (+4.22 pp) | **22.19** (+3.23 bpm) | **61.31** (+4.12 pp) |
| **3** | `eegnet@cal3` | 40.80 | 21.54 | 62.09 |
| **3** | **`red_selfteacher@ft_cal3`** | **43.59** (+2.79 pp) | **23.66** (+2.12 bpm) | **64.19** (+2.10 pp) |
| **4** | `eegnet` | 42.00 | 22.48 | 62.66 |
| **4** | **`red_selfteacher@ft`** | **44.36** (+2.36 pp) | **24.32** (+1.84 bpm) | **65.22** (+2.56 pp) |

## 3. Key conclusions

1. **RED's gain scales strongly as calibration data shrink:** from `+0.81 pp` at 4 training sessions to **`+2.14 pp` (28/28 subjects)** at 1 training session (`+4.49 pp` character accuracy at `R=2`, `+5.59 pp` at `R=6`).
2. **50% calibration-time reduction:** with **1 own calibration session**, `RED + pretraining` reaches **72.53%** single-trial accuracy and **18.96 bits/min** peak ITR — matching plain `EEGNet` trained on **2 full calibration sessions** (`72.65%`, `18.96 bits/min`). With **2 own sessions**, `RED + pretraining` (`74.14%`, `22.19 bits/min`) exceeds **3 sessions** of plain `EEGNet` (`74.02%`, `21.54 bits/min`).
3. **Additivity holds across every budget:** RED adds `+0.99 / +0.87 / +0.79 / +0.72 pp` on top of cross-subject pretraining at `n = 1, 2, 3, 4` sessions respectively, improving **28/28 subjects** in the combined pipeline at every single calibration budget.
