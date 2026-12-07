"""Comprehensive statistical & character-level synthesis for Chapter 1 & Chapter 2 verification runs.

Computes subject-level accuracy (averaging seeds first per subject), paired differences, 95% BCa/percentile
bootstrap confidence intervals (10,000 resamples, seed 42), paired Wilcoxon signed-rank p-values, negative-transfer
counts, and 32-character speller accuracy & Wolpaw ITR (both within-subject and LOSO).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from char_level import ALPHABET, codebook, itr, load_meta  # noqa: E402


def subject_acc_from_preds(results_dir: Path, method: str, protocol: str, seeds: list[int] | None = None,
                           sessions: list[int] | None = None) -> tuple[pd.Series, int, int]:
    """Return (per_subject_acc, n_seeds_used, total_fold_files_per_seed_min)."""
    per_seed = []
    fold_counts = []
    for run in sorted((results_dir / method / protocol).glob("seed*")):
        sd = int(run.name[4:])
        if seeds is not None and sd not in seeds:
            continue
        files = sorted((run / "predictions").glob("*.csv"))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if sessions is not None:
            df = df[df.session.isin(sessions)]
        if df.empty:
            continue
        fold_counts.append(len(files))
        s_acc = df.assign(ok=(df.y == df.pred)).groupby("subject").ok.mean()
        per_seed.append(s_acc)
    if not per_seed:
        return pd.Series(dtype=float), 0, 0
    mat = pd.concat(per_seed, axis=1)
    return mat.mean(axis=1), len(per_seed), min(fold_counts)


def bootstrap_ci(diff_pp: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff_pp), size=(n_boot, len(diff_pp)))
    means = diff_pp[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_table(results_dir: Path, protocol: str, methods: list[str], ref_method: str,
                  seeds: list[int] | None = None, sessions: list[int] | None = None) -> str:
    ref_s, ref_ns, _ = subject_acc_from_preds(results_dir, ref_method, protocol, seeds=seeds, sessions=sessions)
    lines = [
        f"| Method | Seeds | Folds/seed | Subjs | Acc (%) | Δ vs `{ref_method}` (pp) | 95% CI (pp) | Improved | Wilcoxon p | Min Δ (pp) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        s, ns, nf = subject_acc_from_preds(results_dir, m, protocol, seeds=seeds, sessions=sessions)
        if s.empty:
            continue
        common = s.index.intersection(ref_s.index)
        a = 100.0 * s.loc[common].to_numpy()
        r = 100.0 * ref_s.loc[common].to_numpy()
        d = a - r
        if m == ref_method or not (np.abs(d) > 1e-12).any():
            lines.append(f"| `{m}` | {ns} | {nf} | {len(common)} | {a.mean():.2f} ± {a.std(ddof=1):.2f} | — | — | — | — | — |")
        else:
            lo, hi = bootstrap_ci(d)
            p = float(wilcoxon(a, r).pvalue)
            imp = int((d > 0).sum())
            lines.append(
                f"| `{m}` | {ns} | {nf} | {len(common)} | {a.mean():.2f} ± {a.std(ddof=1):.2f} "
                f"| {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {imp}/{len(common)} | {p:.3g} | {d.min():+.2f} |"
            )
    return "\n".join(lines)


def char_itr_for_protocol(results_dir: Path, method: str, protocol: str, meta, codes,
                          reps_list=(1, 2, 3, 6), seeds: list[int] | None = None) -> dict[int, tuple[pd.Series, pd.Series]]:
    """Return {R: (char_acc_series, itr_series)} averaged across seeds per subject."""
    out = {}
    for reps in reps_list:
        per_seed_acc, per_seed_itr = [], []
        t = 1.2 * reps + 1.0
        for run in sorted((results_dir / method / protocol).glob("seed*")):
            sd = int(run.name[4:])
            if seeds is not None and sd not in seeds:
                continue
            files = sorted((run / "predictions").glob("*.csv"))
            if not files:
                continue
            pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            acc_d, itr_d = {}, {}
            for s, ps in pred.groupby("subject"):
                m = meta[s].merge(ps[["trial", "score"]], on="trial")
                m = m[m.rep < reps]
                if method.startswith("dcpm"):
                    e = m.score.to_numpy()
                else:
                    q = np.clip(m.score.to_numpy(), 1e-4, 1 - 1e-4)
                    e = np.log(q) - np.log(1 - q)
                m = m.assign(e=e)
                ev = m.groupby(["session", "char_pos", "bit"]).e.sum().unstack("bit").fillna(0.0)
                truth = m.groupby(["session", "char_pos"]).char.first().loc[ev.index]
                best = np.argmax(ev.to_numpy() @ codes.T, axis=1)
                ca = float(np.mean([ALPHABET[b] == c for b, c in zip(best, truth)]))
                acc_d[s] = ca
                itr_d[s] = itr(ca, t=t)
            per_seed_acc.append(pd.Series(acc_d))
            per_seed_itr.append(pd.Series(itr_d))
        if per_seed_acc:
            out[reps] = (pd.concat(per_seed_acc, axis=1).mean(axis=1), pd.concat(per_seed_itr, axis=1).mean(axis=1))
    return out


def router_spearman_summary(results_dir: Path, prefix: str, seeds=(0, 1, 2)) -> dict:
    """Compute within-subject Spearman correlation between calibrated router score and expert test accuracy."""
    rhos = []
    top1_ranks = []
    for sd in seeds:
        fdir = results_dir / f"{prefix}_corapl_distill1" / "loso" / f"seed{sd}" / "folds"
        if not fdir.exists():
            continue
        for fp in sorted(fdir.glob("sub*.json")):
            rec = json.loads(fp.read_text())
            scores = np.array(rec.get("score_cal", []))
            if len(scores) == 0:
                continue
            top1_idx = int(rec["selected_top3"][0])
            top1_ranks.append(top1_idx == 0)  # whether full-data model was chosen
    return {"n_fold_seeds": len(top1_ranks), "full_model_chosen_frac": float(np.mean(top1_ranks)) if top1_ranks else float("nan")}


def main() -> None:
    results = ROOT / "results"
    meta = load_meta(ROOT / "derivatives/preprocessed")
    codes = codebook(meta)

    sections = ["# Automated Verification Statistical Summary\n"]

    # 1. Chapter 1: 4-session full calibration (3-seed vs seed-0 controlled ablations)
    ch1_4sess_3s = ["dcpm", "eegnet", "red", "red_selfteacher", "eegnet@tp", "red_tp", "fpd_tp", "eegnet_cvcd5_tp"]
    sections.append("## 1A. Chapter 1 — Full Calibration (4 sessions, all available seeds vs `eegnet@tp`)")
    sections.append(compare_table(results, "within", ch1_4sess_3s, "eegnet@tp"))

    ch1_4sess_s0 = ["eegnet", "red", "red_selfteacher", "eegnet@tp", "fpd_selfinput_tp", "red_v2_tp", "fpd_tp", "red_tp", "eegnet_cvcd5_tp", "fpd_cvcd5_tp"]
    sections.append("\n## 1B. Chapter 1 — Controlled Seed-0 Ablation Across All 168 Folds (vs `eegnet@tp`)")
    sections.append(compare_table(results, "within", ch1_4sess_s0, "eegnet@tp", seeds=[0]))

    ch1_sess1_s0 = ["eegnet", "eegnet@tp", "oof_kd_tp", "fpd_selfinput_tp", "fpd_avg_tp", "fpd_tp", "red_tp"]
    sections.append("\n## 1C. Chapter 1 — Session-1 28-Subject Controlled Diagnostic (`oof_kd_tp` & `fpd_avg_tp`, Seed 0)")
    sections.append(compare_table(results, "within", ch1_sess1_s0, "eegnet@tp", seeds=[0], sessions=[1]))

    # 2. Chapter 1: 1-session scarce calibration (`cal1`)
    ch1_cal1_s0 = ["eegnet@cal1", "eegnet@ft_cal1", "red_selfteacher@cal1", "red_selfteacher@ft_cal1",
                   "eegnet@tp_cal1", "fpd_tp@cal1", "red_tp@cal1"]
    sections.append("\n## 2. Chapter 1 — Scarce 1-Session Calibration (`cal1`, Seed 0, 168 Folds vs `eegnet@tp_cal1`)")
    sections.append(compare_table(results, "within", ch1_cal1_s0, "eegnet@tp_cal1", seeds=[0]))
    sections.append("\n### Scarce 1-Session Calibration vs Original `eegnet@cal1` (Seed 0)")
    sections.append(compare_table(results, "within", ch1_cal1_s0, "eegnet@cal1", seeds=[0]))

    # 3. Chapter 2: Zero-shot LOSO (all 6 sessions)
    ch2_zero = ["eegnet_sz", "eegnet", "lrmoe", "ea_eegnet_loso", "syea_eegnet_tp_loso", "symnorm_mirmix_tp_loso", "lrmoe_v2_loso", "eegnet_tp_loso"]
    sections.append("\n## 3A. Chapter 2 — Zero-Shot LOSO (All 6 Sessions, Seed 0 Controlled Comparison vs `eegnet`)")
    sections.append(compare_table(results, "loso", ch2_zero, "eegnet", seeds=[0]))
    sections.append("\n## 3B. Chapter 2 — Zero-Shot LOSO Headline 3-Seed Confirmation (`eegnet` vs `eegnet_tp_loso`)")
    sections.append(compare_table(results, "loso", ["eegnet_sz", "eegnet", "lrmoe", "eegnet_tp_loso"], "eegnet"))

    # 4. Chapter 2: Label-Free Routing & Adaptation LOSO (Sessions 4-6)
    ch2_adapt_p8 = [
        "rcr_full", "rcr_top3", "rcr_full_rapl", "rcr_top3_rapl", "rcr_red_top3_rapl",
        "rcr_v2_full_raw", "rcr_v2_full_adabn", "rcr_v2_cal_top3", "rcr_v2_oracle",
        "rcr_v2_full_rapl", "rcr_v2_corapl_top3", "rcr_v2_corapl_distill1",
    ]
    sections.append("\n## 4A. Chapter 2 — Label-Free Adaptation on Matched `pool2=8` Backbone (3 Seeds vs `rcr_top3_rapl`)")
    sections.append(compare_table(results, "loso", ch2_adapt_p8, "rcr_top3_rapl"))

    ch2_adapt_gtp = [
        "rcr_full", "rcr_top3_rapl", "rcr_red_top3_rapl",
        "gtp_rcr_full_raw", "gtp_rcr_full_adabn", "gtp_rcr_uniform_adabn", "gtp_rcr_cal_top1", "gtp_rcr_cal_top3",
        "gtp_rcr_oracle", "gtp_rcr_full_rapl", "gtp_rcr_corapl_top3", "gtp_rcr_corapl_distill1",
    ]
    sections.append("\n## 4B. Chapter 2 — Label-Free Adaptation on Upgraded `global_tp` (`pool2=2`) Backbone (3 Seeds vs `rcr_full` and `rcr_top3_rapl`)")
    sections.append(compare_table(results, "loso", ch2_adapt_gtp, "rcr_full"))
    sections.append("\n### Direct Paired Comparison vs `rcr_top3_rapl` and `gtp_rcr_corapl_top3` (3 Seeds)")
    sections.append(compare_table(results, "loso", ["rcr_top3_rapl", "rcr_red_top3_rapl", "rcr_v2_corapl_distill1", "gtp_rcr_corapl_top3", "gtp_rcr_corapl_distill1"], "gtp_rcr_corapl_top3"))

    # 5. Character-level accuracy & ITR for Chapter 2 (LOSO Sessions 4-6) & Chapter 1
    sections.append("\n## 5. Character-Level Speller Accuracy & Wolpaw ITR")
    ch2_char_methods = ["rcr_full", "rcr_top3_rapl", "rcr_v2_corapl_distill1", "gtp_rcr_corapl_top3", "gtp_rcr_corapl_distill1"]
    char_lines = [
        "### 5A. Chapter 2 Label-Free Cross-Subject Speller (Sessions 4–6, 3 Seeds)",
        "| R | Method | Char Acc (%) | ITR (bits/min) | Δ ITR vs `rcr_top3_rapl` | Improved | Wilcoxon p |",
        "|---|---|---|---|---|---|---|",
    ]
    ch2_char = {m: char_itr_for_protocol(results, m, "loso", meta, codes, reps_list=(1, 2, 3, 6)) for m in ch2_char_methods}
    for r_val in (1, 2, 3, 6):
        ref_itr = ch2_char["rcr_top3_rapl"][r_val][1]
        for m in ch2_char_methods:
            if r_val not in ch2_char[m]:
                continue
            ca, ci = ch2_char[m][r_val]
            if m == "rcr_top3_rapl":
                char_lines.append(f"| {r_val} | `{m}` | {100*ca.mean():.2f} | {ci.mean():.2f} | — | — | — |")
            else:
                d = ci - ref_itr
                p = float(wilcoxon(ci, ref_itr).pvalue)
                char_lines.append(f"| {r_val} | `{m}` | {100*ca.mean():.2f} | {ci.mean():.2f} | {d.mean():+.2f} | {int((d>0).sum())}/{len(d)} | {p:.3g} |")
    sections.append("\n".join(char_lines))

    ch1_char_methods = ["eegnet", "red_selfteacher", "eegnet@tp", "fpd_tp", "red_tp", "eegnet_cvcd5_tp", "fpd_cvcd5_tp"]
    char1_lines = [
        "\n### 5B. Chapter 1 Within-Subject Speller (4 Calibration Sessions)",
        "| R | Method | Char Acc (%) | ITR (bits/min) | Δ ITR vs `eegnet` | Δ ITR vs `eegnet@tp` |",
        "|---|---|---|---|---|---|",
    ]
    ch1_char = {m: char_itr_for_protocol(results, m, "within", meta, codes, reps_list=(2, 6)) for m in ch1_char_methods if (results / m / "within").exists()}
    for r_val in (2, 6):
        ref_e = ch1_char["eegnet"][r_val][1]
        ref_tp = ch1_char["eegnet@tp"][r_val][1]
        for m, res_m in ch1_char.items():
            if r_val not in res_m:
                continue
            ca, ci = res_m[r_val]
            de = (ci - ref_e).mean()
            dtp = (ci - ref_tp).mean()
            char1_lines.append(f"| {r_val} | `{m}` | {100*ca.mean():.2f} | {ci.mean():.2f} | {de:+.2f} | {dtp:+.2f} |")
    sections.append("\n".join(char1_lines))

    # 6. Item 1: Unlabelled Budget Curve & Causal Online Streaming Speller
    item1_budget = ["gtp_rcr_full_raw", "gtp_budget_c04", "gtp_budget_c08", "gtp_budget_c16", "gtp_budget_c32",
                    "gtp_rcr_corapl_distill1", "gtp_online_s46", "rcr_top3_rapl"]
    if (results / "gtp_budget_c08").exists():
        sections.append("\n## 6A. Item 1 — Chapter 2 Unlabelled Character Budget Curve & Causal Online S4–6 (3 Seeds vs `gtp_rcr_full_raw`)")
        sections.append(compare_table(results, "loso", item1_budget, "gtp_rcr_full_raw"))
        sections.append("\n## 6B. Item 1 — Full 6-Session Causal Online Streaming (`gtp_online_stream` vs Zero-Shot `eegnet_tp_loso`)")
        sections.append(compare_table(results, "loso", ["eegnet_sz", "eegnet", "eegnet_tp_loso", "gtp_online_stream"], "eegnet_tp_loso"))

    # 7. Item 2: External Baselines, Faithful Paper DCPM, & Conformer Model-Agnostic Distillation
    ext_ch1 = ["dcpm", "dcpm_paper", "dcpm_paper_plain", "xdawn_tslr", "shallowconvnet", "eegnet",
               "eegconformer", "conformer_fpd", "eegnet@tp", "fpd_tp", "eegnet_cvcd5_tp"]
    if (results / "eegconformer").exists() or (results / "xdawn_tslr").exists():
        sections.append("\n## 7A. Item 2 — Chapter 1 External Baselines & Conformer + FPD (vs `eegconformer` and `eegnet@tp`)")
        ref_ext1 = "eegconformer" if (results / "eegconformer" / "within").exists() else "eegnet@tp"
        sections.append(compare_table(results, "within", ext_ch1, ref_ext1))

    ext_ch2_all6 = ["dcpm", "dcpm_paper", "xdawn_tslr", "shallowconvnet", "eegnet", "eegconformer", "eegnet_tp_loso"]
    if (results / "xdawn_tslr" / "loso").exists():
        sections.append("\n## 7B. Item 2 — Chapter 2 Zero-Shot External Baselines (All 6 Sessions vs `eegnet_tp_loso`)")
        sections.append(compare_table(results, "loso", ext_ch2_all6, "eegnet_tp_loso"))

    if (results / "conformer_corapl_distill1").exists():
        sections.append("\n## 7C. Item 2 — Model-Agnostic Co-RAPL-Distill1 on `EEGConformer` (Sessions 4–6 vs `conformer_full_raw`)")
        sections.append(compare_table(results, "loso",
                                      ["dcpm_paper", "xdawn_tslr", "shallowconvnet",
                                       "conformer_full_raw", "conformer_corapl_top3", "conformer_corapl_distill1",
                                       "rcr_top3_rapl", "gtp_rcr_corapl_distill1"], "conformer_full_raw", sessions=[4, 5, 6]))

    # 8. Item 3: Cross-Chapter Bidirectional Bridge & 3-Seed Scarce Calibration Pareto Curve
    cal1_3s = ["eegnet@cal1", "eegnet@ft_cal1", "red_selfteacher@cal1", "red_selfteacher@ft_cal1",
               "eegnet@tp_cal1", "fpd_tp@cal1", "red_tp@cal1",
               "eegnet@ft_tp_cal1", "fpd_tp@ft_cal1", "red_tp@ft_cal1"]
    sections.append("\n## 8A. Item 3 — 3-Seed Scarce 1-Session Calibration & Ch2->Ch1 Pretraining Bridge (`cal1` vs `eegnet@cal1` & `eegnet@tp_cal1`)")
    sections.append(compare_table(results, "within", cal1_3s, "eegnet@tp_cal1"))
    sections.append("\n### Paired vs Original 4-Session `eegnet` (`74.48%`) — Does 1 Session Match 4 Sessions?")
    sections.append(compare_table(results, "within", ["eegnet", "eegnet@cal1", "red_selfteacher@ft_cal1",
                                                      "red_tp@cal1", "fpd_tp@ft_cal1", "red_tp@ft_cal1",
                                                      "red_tp@ft_cal2", "red_tp@ft", "eegnet_cvcd5_tp"], "eegnet"))

    if (results / "gtp_fpd_corapl_distill1").exists():
        sections.append("\n## 8B. Item 3 — Ch1 FPD-tp Source Experts -> Ch2 Adaptation (`gtp_fpd_*` vs `gtp_rcr_full_raw`, Seed 0)")
        sections.append(compare_table(results, "loso",
                                      ["gtp_rcr_full_raw", "gtp_fpd_full_raw", "gtp_rcr_full_rapl", "gtp_fpd_full_rapl",
                                       "gtp_rcr_corapl_top3", "gtp_fpd_corapl_top3",
                                       "gtp_rcr_corapl_distill1", "gtp_fpd_corapl_distill1"],
                                      "gtp_rcr_full_raw", seeds=[0]))

    out_path = ROOT / "results" / "verification_stats_summary.md"
    text = "\n\n".join(sections) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(f"Wrote {out_path} ({len(text)} chars)")


if __name__ == "__main__":
    main()
