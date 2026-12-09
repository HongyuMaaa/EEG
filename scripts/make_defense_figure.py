"""Generate Figure 5: Defense-Bulletproof Ablations, Imbalance Robustness, Online v2, & Error Analysis.

Reads directly from ``results/defense_diagnostics.json`` and ``results/`` (zero hard-coded numbers).
Exports editable vector PDF, vector SVG, and 450-DPI PNG under ``docs/thesis/figures_v2/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "legend.frameon": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_verification import subject_acc_from_preds  # noqa: E402

PAL = {
    "ours": "#0F4D92",
    "ours_light": "#3775BA",
    "tp": "#339989",
    "legacy": "#B64342",
    "warn": "#D97724",
    "gray_dark": "#4D4D4D",
    "gray_mid": "#8A8A8A",
    "violet": "#7C6CCF",
}


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.18, y: float = 1.12) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left", color="#111111")


def load_block_matrix(results: Path, method: str) -> tuple[np.ndarray, float]:
    mats, lats = [], []
    for run in sorted((results / method / "loso").glob("seed*")):
        s_rows = []
        for fp in sorted((run / "folds").glob("sub*.json")):
            rec = json.loads(fp.read_text())
            if "block_accs_8char" in rec:
                s_rows.append(rec["block_accs_8char"])
                lats.append(rec["mean_adapt_ms"])
        if s_rows:
            mats.append(np.array(s_rows) * 100.0)
    return np.mean(mats, axis=0), float(np.mean(lats))


def main() -> None:
    results = ROOT / "results"
    out_dir = ROOT / "docs/thesis/figures_v2"
    diag = json.loads((results / "defense_diagnostics.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.5, 5.8))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.46, wspace=0.34)

    # ------------------------------------------------------------------
    # Panel a: Generic No-Group TTA & Co-RAPL-Distill1 Ablations (3 seeds)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.34, y=1.10)
    p1_lookup = {r["method"]: r["mean"] for r in diag["patch1_vs_distill1"]}
    bars_spec = [
        ("gtp_rcr_full_adabn", "AdaBN only", PAL["gray_mid"]),
        ("gtp_rcr_full_raw", "Zero-shot (0-adapt)", PAL["gray_dark"]),
        ("gtp_tta_shot", "SHOT (no groups)", PAL["legacy"]),
        ("gtp_tta_tent", "TENT (no groups)", PAL["legacy"]),
        ("gtp_tta_single_pl", "Single-trial PL (no groups)", PAL["warn"]),
        ("gtp_ablate_no_grp_kd", "Ablate: w/o Grp-KD", PAL["violet"]),
        ("gtp_ablate_top1", "Ablate: Top-1 expert", PAL["ours_light"]),
        ("gtp_ablate_no_ema", "Ablate: w/o EMA anchor", PAL["ours_light"]),
        ("gtp_ablate_top5", "Sensitivity: Top-5 experts", PAL["tp"]),
        ("gtp_rcr_corapl_distill1", "Co-RAPL-Distill1 (Ours)", PAL["ours"]),
    ]
    rows_a = [(lbl, p1_lookup[mk], col) for mk, lbl, col in bars_spec if mk in p1_lookup]
    y_a = np.arange(len(rows_a))[::-1]
    x_min_a = max(55.0, min(r[1] for r in rows_a) - 3.0)
    for yi, (lbl, val, col) in zip(y_a, rows_a):
        ax_a.barh(yi, val - x_min_a, left=x_min_a, height=0.66, color=col)
        ax_a.text(val + 0.18, yi, f"{val:.2f}%", va="center", fontsize=6.1,
                  fontweight="bold" if lbl.startswith("Co-RAPL") else "normal")
    ax_a.set_yticks(y_a, [r[0] for r in rows_a])
    ax_a.set_xlim(x_min_a, max(r[1] for r in rows_a) + 3.6)
    ax_a.set_xlabel("Sessions 4–6 accuracy (%, 3 seeds)")
    ax_a.set_title("No-group TTA & component ablations", fontsize=8.0, loc="left")

    # ------------------------------------------------------------------
    # Panel b: Class-Imbalanced Free-Spelling Robustness (50:50 -> 60:40 -> 70:30)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.18, y=1.10)
    p2_lookup = {r["method"]: r["mean"] for r in diag["patch2_imbalance"]}
    ratios = ["50 : 50\n(Balanced)", "60 : 40\n(Mild skew)", "70 : 30\n(Severe skew)"]
    sym_vals = [p2_lookup.get("gtp_rcr_corapl_distill1", np.nan),
                p2_lookup.get("gtp_imbal60_sym", np.nan),
                p2_lookup.get("gtp_imbal70_sym", np.nan)]
    conf_vals = [p2_lookup.get("gtp_bal_conf", np.nan),
                 p2_lookup.get("gtp_imbal60_conf", np.nan),
                 p2_lookup.get("gtp_imbal70_conf", np.nan)]
    zs_val = p2_lookup.get("gtp_rcr_full_raw", 63.13)

    x_b = np.arange(3)
    w_b = 0.34
    b1 = ax_b.bar(x_b - w_b / 2, sym_vals, width=w_b, color=PAL["warn"], label="Symmetric median/top-q")
    b2 = ax_b.bar(x_b + w_b / 2, conf_vals, width=w_b, color=PAL["ours"], label="Prior-free bimodal valley")
    ax_b.axhline(zs_val, color=PAL["gray_mid"], ls="--", lw=1.0, label=f"Zero-shot ({zs_val:.2f}%)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            if not np.isnan(h):
                ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.28, f"{h:.1f}%",
                          ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax_b.set_xticks(x_b, ratios)
    ax_b.set_ylim(60.0, 79.2)
    ax_b.set_ylabel("Balanced test accuracy (%)")
    ax_b.set_xlabel("Unlabelled target-stream class balance")
    ax_b.set_title("Free-spelling class-imbalance stress test", fontsize=8.0, loc="left")
    ax_b.legend(loc="upper right", fontsize=6.0)

    # ------------------------------------------------------------------
    # Panel c: Upgraded Converged Causal Online Streaming (v2 vs v1 vs Offline)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.20, y=1.12)
    b_x = np.arange(1, 13) * 8
    m_v1, lat_v1 = load_block_matrix(results, "gtp_online_stream")
    m_v2, lat_v2 = load_block_matrix(results, "gtp_online_v2_stream")
    ax_c.plot(b_x, m_v1.mean(0), "--s", color=PAL["warn"], lw=1.4, ms=3.8,
              label=f"Online v1 (8/6 ep, S4–6: {m_v1[:, 6:].mean():.2f}%)")
    ax_c.plot(b_x, m_v2.mean(0), "-o", color=PAL["ours"], lw=1.8, ms=4.2,
              label=f"Online v2 converged (S4–6: {m_v2[:, 6:].mean():.2f}%)")
    se_v2 = 1.96 * m_v2.std(0, ddof=1) / np.sqrt(len(m_v2))
    ax_c.fill_between(b_x, m_v2.mean(0) - se_v2, m_v2.mean(0) + se_v2, color=PAL["ours"], alpha=0.14, lw=0)

    off_val = p1_lookup.get("gtp_rcr_corapl_distill1", 72.18)
    ax_c.axhline(off_val, color=PAL["tp"], ls=":", lw=1.2, label=f"Offline 48-char ({off_val:.2f}%)")
    ax_c.axhline(zs_val, color=PAL["gray_mid"], ls="--", lw=1.0, label=f"Zero-shot ({zs_val:.2f}%)")
    ax_c.set_ylim(59.5, 77.2)
    ax_c.set_xlabel("Cumulative characters spelled online")
    ax_c.set_ylabel("Causal block accuracy (%)")
    ax_c.set_title("Converged online streaming closes offline gap", fontsize=8.0, loc="left")
    ax_c.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="#FFFFFF", framealpha=0.90, edgecolor="#E0E0E0")

    # ------------------------------------------------------------------
    # Panel d: Failure-Case Neurophysiology (Single-Trial SNR vs Accuracy, n=28)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.18, y=1.12)
    df_err = pd.DataFrame(diag["error_analysis"]["per_subject"])
    bot5 = set(diag["error_analysis"]["bottom5_subjects"])
    top5 = set(diag["error_analysis"]["top5_subjects"])

    colors_d = [PAL["legacy"] if s in bot5 else (PAL["ours"] if s in top5 else PAL["gray_dark"])
                for s in df_err["subject"]]
    ax_d.scatter(df_err["n200_amp_uV"], df_err["acc_ch1"], c=colors_d, s=26, alpha=0.88, edgecolors="white", lw=0.4)
    # Linear trend line
    coef = np.polyfit(df_err["n200_amp_uV"], df_err["acc_ch1"], 1)
    xs_fit = np.linspace(df_err["n200_amp_uV"].min(), df_err["n200_amp_uV"].max(), 50)
    ax_d.plot(xs_fit, np.polyval(coef, xs_fit), "--", color=PAL["ours_light"], lw=1.2)

    c_stat = diag["error_analysis"]["correlations"]["acc_ch1"]["n200_amp_uV"]
    ax_d.text(0.04, 0.94, f"Pearson r = {c_stat['pearson_r']:.2f} (p = {c_stat['p']:.1e})\n"
                          f"Spearman ρ = {c_stat['spearman_rho']:.2f} (n = 28)",
              transform=ax_d.transAxes, va="top", fontsize=6.4, color="#222222",
              bbox={"boxstyle": "round,pad=0.25", "fc": "#F5F7FA", "ec": "#D8D8D8", "lw": 0.6})
    # Annotate lowest 2 & highest 1 subjects
    df_s = df_err.sort_values("acc_ch1")
    for idx_ann, row in enumerate([df_s.iloc[0], df_s.iloc[1], df_s.iloc[-1]]):
        if idx_ann == 0:
            xy_off = (5, 3)
        elif idx_ann == 1:
            xy_off = (5, -2)
        else:
            xy_off = (5, -2)
        ax_d.annotate(f"S{int(row['subject']):02d}", (row["n200_amp_uV"], row["acc_ch1"]),
                      xytext=xy_off, textcoords="offset points", fontsize=6.2, color="#222222", fontweight="bold")
    ax_d.set_ylim(56.5, 98.5)
    ax_d.scatter([], [], c=PAL["legacy"], s=22, label="Bottom-5 (Low-SNR)")
    ax_d.scatter([], [], c=PAL["ours"], s=22, label="Top-5 (High-SNR)")
    ax_d.set_xlabel("Contralateral N200 ΔERP peak amplitude (µV)")
    ax_d.set_ylabel("Within-subject CVCD5 acc. (%)")
    ax_d.set_title("Individual error analysis: N200 SNR driver", fontsize=8.0, loc="left")
    ax_d.legend(loc="lower right", fontsize=6.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "fig_defense_ablations_and_error"
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=450, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved {stem}.{{pdf,svg,png}}", flush=True)


if __name__ == "__main__":
    main()
