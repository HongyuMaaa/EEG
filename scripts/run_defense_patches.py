"""Defense-Bulletproof Upgrade Suite (Patches 1-3) on RTX 3060.

Reuses cached 3-seed x 28-subject LOSO 9-expert checkpoints (``checkpoints/ch2_gtp_experts/seed{0,1,2}/subXX.pt``)
so zero source experts need to be retrained. Covers:

Patch 1 — Generic No-Group TTA Baselines & Co-RAPL-Distill1 Component/Sensitivity Ablations (3 seeds x 28 subjects):
  - ``gtp_tta_tent``           : TENT (Wang et al., ICLR 2021) BN-affine entropy minimisation on single trials
  - ``gtp_tta_shot``           : SHOT (Liang et al., ICML 2020) IM loss + feature-centroid single-trial PL
  - ``gtp_tta_single_pl``      : Co-RAPL-Distill1 with repetition groups disabled (1-variable causal ablation)
  - ``gtp_ablate_no_ema``      : Co-RAPL-Distill1 with ``ema_anchor = 0.0``
  - ``gtp_ablate_no_grp_kd``   : Co-RAPL-Distill1 with ``grp_kd_w = 0.0`` (100% trial logits, 0% group consensus)
  - ``gtp_ablate_top1`` / ``top5`` / ``top9`` : Top-K expert count sensitivity (with K=3 already in results/)
  - ``gtp_ablate_q25`` / ``q45``              : Pseudo-label quantile sensitivity (with q=0.35 already in results/)

Patch 2 — Class-Imbalanced Free-Spelling Robustness (60:40 and 65:35 streams, 3 seeds x 28 subjects):
  - ``gtp_imbal60_sym`` / ``gtp_imbal65_sym``   : Symmetric median/top-q Co-RAPL-Distill1 under 60:40 / 65:35
  - ``gtp_bal_conf`` / ``gtp_imbal60_conf`` / ``gtp_imbal65_conf`` : Prior-free confidence-threshold Co-RAPL-Distill1

Patch 3 — Upgraded Converged Causal Online Block-Streaming Speller (3 seeds x 28 subjects):
  - ``gtp_online_v2_stream`` & ``gtp_online_v2_s46`` : Pooled sliding-window normalization + converged 18/12-epoch
    causal updates every 8 characters across all 6 sessions (96 chars), closing the offline-online gap.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import os
import sys
import time
from pathlib import Path

if os.name == "nt":
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from aved.adapt import GroupBank, adabn  # noqa: E402
from aved.data import SUBJECTS, load_dataset  # noqa: E402
from aved.train import VRAM_HELP, limit_gpu_memory, resolve_device  # noqa: E402
from aved.train_red import _kd  # noqa: E402
from run_ch2_verify import (  # noqa: E402
    EST_SESSIONS,
    TEST_SESSIONS,
    calibrated_consistency,
    predict_adabn_probs,
    save_loso,
)
import run_item1_streaming as r1s  # noqa: E402
from run_item1_streaming import (  # noqa: E402
    _pace_sleep,
    get_or_train_9experts,
    load_sub_char_pos,
)


def _diversity(p: torch.Tensor) -> torch.Tensor:
    pm = p.mean(0)
    return (pm * torch.log(pm + 1e-8)).sum()


@torch.no_grad()
def _extract_f2_and_logits(net: nn.Module, X: torch.Tensor, bs: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    net.eval()
    f2s, los = [], []
    for i in range(0, len(X), bs):
        _, f2, lo = net.encode_deterministic(X[i:i + bs])
        f2s.append(f2)
        los.append(lo)
    return torch.cat(f2s, 0), torch.cat(los, 0)


# --------------------------------------------------------------------------------------
# Generic Single-Trial TTA Baselines (Zero Repetition-Group Structure)
# --------------------------------------------------------------------------------------

def run_tent(adabn_net: nn.Module, Xe: torch.Tensor, Xt: torch.Tensor, seed: int,
             epochs: int = 20, lr: float = 5e-4, bs: int = 64) -> np.ndarray:
    """TENT (Wang et al., ICLR 2021): optimise BN affine params via single-trial entropy + diversity."""
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    m = copy.deepcopy(adabn_net).eval()
    params = [p for mod in m.modules() if isinstance(mod, nn.BatchNorm2d) for p in mod.parameters()]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    n = len(Xe)
    for _ in range(epochs):
        m.eval()
        perm = torch.randperm(n, generator=gen).to(Xe.device)
        for step_i, i in enumerate(range(0, n, bs)):
            b = perm[i:i + bs]
            lo = m(Xe[b])
            p = torch.softmax(lo, 1)
            ent = -(p * torch.log(p + 1e-8)).sum(1).mean()
            loss = ent + _diversity(p)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            _pace_sleep(step_i, every=4, device=Xe.device)
    m.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(m(Xt[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt), 2048)]).cpu().numpy()


def run_shot(adabn_net: nn.Module, Xe: torch.Tensor, Xt: torch.Tensor, seed: int,
             epochs: int = 20, lr: float = 5e-4, bs: int = 64, beta_pl: float = 0.3) -> np.ndarray:
    """SHOT (Liang et al., ICML 2020): Information Maximisation + cosine nearest-centroid single-trial PL."""
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    m = copy.deepcopy(adabn_net).eval()
    params = [p for name, p in m.named_parameters() if not name.startswith("classifier")]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    n = len(Xe)
    for _ in range(epochs):
        # Compute probability-weighted feature centroids & 1-step refined cosine pseudo-labels (exact SHOT)
        with torch.no_grad():
            f2, lo_all = _extract_f2_and_logits(m, Xe)
            f2_n = F.normalize(f2, dim=1)
            probs = torch.softmax(lo_all, 1)  # (N, 2)
            # Round 1 weighted centroids
            c0 = (probs[:, 0:1] * f2_n).sum(0) / (probs[:, 0].sum() + 1e-8)
            c1 = (probs[:, 1:2] * f2_n).sum(0) / (probs[:, 1].sum() + 1e-8)
            cents = F.normalize(torch.stack([c0, c1], 0), dim=1)  # (2, D)
            pl = (f2_n @ cents.T).argmax(1)
            # Round 2 centroid refinement
            oh = F.one_hot(pl, 2).float()
            c0_r = (oh[:, 0:1] * f2_n).sum(0) / (oh[:, 0].sum() + 1e-8)
            c1_r = (oh[:, 1:2] * f2_n).sum(0) / (oh[:, 1].sum() + 1e-8)
            cents2 = F.normalize(torch.stack([c0_r, c1_r], 0), dim=1)
            pl = (f2_n @ cents2.T).argmax(1)

        m.eval()
        perm = torch.randperm(n, generator=gen).to(Xe.device)
        for step_i, i in enumerate(range(0, n, bs)):
            b = perm[i:i + bs]
            lo = m(Xe[b])
            p = torch.softmax(lo, 1)
            ent = -(p * torch.log(p + 1e-8)).sum(1).mean()
            loss = ent + _diversity(p) + beta_pl * F.cross_entropy(lo, pl[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            m.apply_max_norm()
            _pace_sleep(step_i, every=4, device=Xe.device)
    m.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(m(Xt[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt), 2048)]).cpu().numpy()


# --------------------------------------------------------------------------------------
# Flexible Co-RAPL-Distill1 Engine (Supports Ablations, Prior-Free Conf Mode, & Online v2)
# --------------------------------------------------------------------------------------

def _bimodal_threshold(z: torch.Tensor, n_iter: int = 12) -> torch.Tensor:
    """Shift-invariant, imbalance-invariant 1D 2-means valley threshold for bimodal group log-odds."""
    z_f = z.float()
    if len(z_f) < 4:
        return z_f.median()
    mu0 = torch.quantile(z_f, 0.20)
    mu1 = torch.quantile(z_f, 0.80)
    t = 0.5 * (mu0 + mu1)
    for _ in range(n_iter):
        m1 = z_f >= t
        if not m1.any() or m1.all():
            break
        mu0 = z_f[~m1].mean()
        mu1 = z_f[m1].mean()
        t = 0.5 * (mu0 + mu1)
    return t


def prior_free_group_score(prob: np.ndarray, groups: np.ndarray, sessions: np.ndarray) -> float:
    """Label-free expert routing score without any 50:50 class-balance prior.

    Uses per-session 1D bimodal valley centering (removes domain shift without assuming 50:50) combined with
    between-group vs within-group log-odds variance ratio (R^2).
    """
    q = np.clip(prob, 1e-4, 1.0 - 1e-4)
    lo = np.log(q) - np.log(1.0 - q)
    df = pd.DataFrame({"p": prob, "lo": lo, "g": groups, "s": sessions})
    gm = df.groupby("g").agg(lo_g=("lo", "mean"), s=("s", "first"))
    # Shift-invariant, imbalance-invariant 1D bimodal valley threshold per session
    lo_c = np.empty_like(lo)
    g_lab = pd.Series(index=gm.index, dtype=int)
    for s_id, sub_g in gm.groupby("s"):
        t_val = float(_bimodal_threshold(torch.as_tensor(sub_g["lo_g"].to_numpy())).item())
        s_mask = (sessions == s_id)
        lo_c[s_mask] = lo[s_mask] - t_val
        g_lab.loc[sub_g.index] = (sub_g["lo_g"].to_numpy() >= t_val).astype(int)
    cons_cal = float(((lo_c >= 0.0).astype(int) == g_lab.loc[groups].to_numpy()).mean())
    var_tot = float(np.var(lo_c)) + 1e-8
    var_grp = float(np.var(df.assign(lo_c=lo_c).groupby("g")["lo_c"].transform("mean").to_numpy()))
    r2_rep = var_grp / var_tot
    return 0.7 * cons_cal + 0.3 * r2_rep


def co_rapl_distill_general(
    top_experts: list[dict],
    groups_est: np.ndarray,
    sess_est: np.ndarray,
    device: torch.device,
    seed: int,
    *,
    epochs: int = 20,
    distill_epochs: int = 15,
    q_frac: float = 0.35,
    ema_anchor: float = 0.20,
    grp_kd_w: float = 0.60,
    mode: str = "sym",          # "sym" (session-balanced top-q), "pooled_sym" (window-balanced), or "conf" (bimodal prior-free)
    div_weight: float = 1.0,
    bs: int = 128,
    lr: float = 6e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Unified Co-RAPL + Single-Model Consensus Distillation supporting all ablation & free-spelling modes."""
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bank = GroupBank(groups_est, device)
    gidx = bank.trial_group
    _, first = np.unique(groups_est, return_index=True)
    group_sess = torch.as_tensor(sess_est[first], device=device)

    models, opts = [], []
    for e in top_experts:
        m = copy.deepcopy(e["adabn_net"]).to(device).eval()
        params = [p for n, p in m.named_parameters() if not n.startswith("classifier")]
        for p in m.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        models.append(m)
        opts.append(torch.optim.Adam(params, lr=lr))

    @torch.no_grad()
    def ensemble_group_p1() -> torch.Tensor:
        ps = []
        for m, e in zip(models, top_experts):
            m.eval()
            Xe = e["Xe"]
            ps.append(torch.cat([torch.softmax(m(Xe[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xe), 2048)]))
        p_mean = torch.stack(ps, 0).mean(0)
        return torch.zeros(len(bank.counts), device=device).index_add_(0, gidx, p_mean) / bank.counts.float()

    gp_init = ensemble_group_p1()
    n_trials = len(groups_est)

    for _ in range(epochs):
        gp_cur = (1.0 - ema_anchor) * ensemble_group_p1() + ema_anchor * gp_init
        lab = torch.zeros(len(gp_cur), dtype=torch.long, device=device)
        gkeep = torch.zeros(len(gp_cur), dtype=torch.bool, device=device)

        if mode == "sym":
            for s_id in torch.unique(group_sess):
                g_in_s = torch.nonzero(group_sess == s_id).flatten()
                order = g_in_s[torch.argsort(gp_cur[g_in_s])]
                q = min(int(round(q_frac * len(order))), len(order) // 2)
                if q > 0:
                    lab[order[-q:]] = 1
                    gkeep[order[:q]] = True
                    gkeep[order[-q:]] = True
        elif mode == "pooled_sym":
            order = torch.argsort(gp_cur)
            q = min(int(round(q_frac * len(order))), len(order) // 2)
            if q > 0:
                lab[order[-q:]] = 1
                gkeep[order[:q]] = True
                gkeep[order[-q:]] = True
        elif mode == "conf":
            # Shift-invariant, prior-free 1D bimodal valley selection per session:
            # removes arbitrary domain logit shift WITHOUT forcing 50:50 class balance!
            gp_clamped = gp_cur.clamp(1e-4, 1.0 - 1e-4)
            z_cur = torch.log(gp_clamped) - torch.log(1.0 - gp_clamped)
            for s_id in torch.unique(group_sess):
                g_in_s = torch.nonzero(group_sess == s_id).flatten()
                zs = z_cur[g_in_s]
                t_val = _bimodal_threshold(zs)
                zc = zs - t_val
                k_sel = max(2, min(len(g_in_s), int(round(2.0 * q_frac * len(g_in_s)))))
                top_local = torch.topk(zc.abs(), k_sel).indices
                sel_g = g_in_s[top_local]
                gkeep[sel_g] = True
                lab[sel_g] = (zc[top_local] >= 0.0).long()
                # Mild anti-collapse guard: ensure >= 12% minority representation
                n_pos = int((lab[sel_g] == 1).sum().item())
                min_cls = max(1, int(round(0.12 * k_sel)))
                if n_pos < min_cls or (k_sel - n_pos) < min_cls:
                    order = g_in_s[torch.argsort(zc)]
                    lab[order[-min_cls:]] = 1
                    lab[order[:min_cls]] = 0
                    gkeep[order[-min_cls:]] = True
                    gkeep[order[:min_cls]] = True
        else:
            raise ValueError(f"Unknown mode: {mode}")

        pseudo, keep = lab[gidx], gkeep[gidx]
        perm = torch.randperm(n_trials, generator=gen).to(device)
        for step_i, i in enumerate(range(0, n_trials, bs)):
            b = perm[i:i + bs]
            kb = keep[b]
            if not kb.any():
                continue
            for m, opt, e in zip(models, opts, top_experts):
                m.eval()
                lo = m(e["Xe"][b])
                pm = torch.softmax(lo, 1).mean(0)
                div = (pm * torch.log(pm + 1e-8)).sum()
                loss = F.cross_entropy(lo[kb], pseudo[b][kb]) + div_weight * div
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                m.apply_max_norm()
            _pace_sleep(step_i, every=4, device=device)

    with torch.no_grad():
        corapl_test_probs, ens_est_logits = [], []
        for m, e in zip(models, top_experts):
            m.eval()
            Xt, Xe = e["Xt"], e["Xe"]
            corapl_test_probs.append(
                torch.cat([torch.softmax(m(Xt[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt), 2048)]).cpu().numpy()
            )
            ens_est_logits.append(torch.cat([m(Xe[i:i + 2048]) for i in range(0, len(Xe), 2048)]))
        corapl_prob = np.mean(corapl_test_probs, axis=0)
        mean_est_logits = torch.stack(ens_est_logits, 0).mean(0)
        grp_logits = torch.zeros(len(bank.counts), 2, device=device).index_add_(0, gidx, mean_est_logits) / bank.counts[:, None].float()
        grp_diff = grp_logits[:, 1] - grp_logits[:, 0]
        if mode == "sym":
            for s_id in torch.unique(group_sess):
                gs = group_sess == s_id
                grp_diff[gs] = grp_diff[gs] - grp_diff[gs].median()
        elif mode == "pooled_sym":
            grp_diff = grp_diff - grp_diff.median()
        elif mode == "conf":
            for s_id in torch.unique(group_sess):
                gs = group_sess == s_id
                grp_diff[gs] = grp_diff[gs] - _bimodal_threshold(grp_diff[gs])
        clean_grp_logits = torch.stack([-0.5 * grp_diff, 0.5 * grp_diff], dim=1)[gidx]

    Xe0, Xt0 = top_experts[0]["Xe"], top_experts[0]["Xt"]
    single = copy.deepcopy(models[0]).to(device)
    for p in single.parameters():
        p.requires_grad_(True)
    opt_s = torch.optim.Adam(single.parameters(), lr=lr)
    tau = 2.0
    trial_kd_w = 1.0 - grp_kd_w
    for _ in range(distill_epochs):
        single.eval()
        perm = torch.randperm(n_trials, generator=gen).to(device)
        for step_i, i in enumerate(range(0, n_trials, bs)):
            b = perm[i:i + bs]
            lo = single(Xe0[b])
            loss = torch.zeros((), device=device)
            if grp_kd_w > 0.0:
                loss = loss + grp_kd_w * (tau ** 2) * _kd(lo, clean_grp_logits[b], tau)
            if trial_kd_w > 0.0:
                loss = loss + trial_kd_w * (tau ** 2) * _kd(lo, mean_est_logits[b], tau)
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            single.apply_max_norm()
            _pace_sleep(step_i, every=4, device=device)

    single.eval()
    with torch.no_grad():
        distill_prob = torch.cat([torch.softmax(single(Xt0[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt0), 2048)]).cpu().numpy()
    return corapl_prob, distill_prob


def subsample_imbalanced_indices(est_indices: np.ndarray, y_all: np.ndarray, grp_all: np.ndarray,
                                 sess_all: np.ndarray, maj_ratio: float, maj_cls: int, seed_rng: int) -> np.ndarray:
    """Create realistic class-imbalanced adaptation subset at the repetition-group level (exact maj_ratio per session)."""
    rng = np.random.default_rng(seed_rng)
    kept_groups = []
    for s_id in np.unique(sess_all[est_indices]):
        in_s = est_indices[sess_all[est_indices] == s_id]
        ug, first = np.unique(grp_all[in_s], return_index=True)
        gy = y_all[in_s[first]]
        g_maj = ug[gy == maj_cls]
        g_min = ug[gy != maj_cls]
        n_min_keep = max(1, min(len(g_min), int(round(len(g_maj) * (1.0 - maj_ratio) / maj_ratio))))
        sel_min = rng.choice(g_min, size=n_min_keep, replace=False)
        kept_groups.append(np.concatenate([g_maj, sel_min]))
    keep_g = np.concatenate(kept_groups)
    return est_indices[np.isin(grp_all[est_indices], keep_g)]


def prepare_experts(raw_experts: list[dict], X_est_raw: np.ndarray, groups_est: np.ndarray,
                    sess_est: np.ndarray, X_test_raw: np.ndarray, device: torch.device,
                    prior_free_route: bool = False) -> tuple[list[dict], np.ndarray]:
    prepared = []
    for e in raw_experts:
        mu, sd = e["mu"][:, None], e["sd"][:, None]
        Xe = torch.from_numpy(((X_est_raw - mu) / sd).astype(np.float32)).to(device)
        Xt = torch.from_numpy(((X_test_raw - mu) / sd).astype(np.float32)).to(device)
        pe_ada, pt_ada, adabn_net = predict_adabn_probs(e["net"], Xe, Xt)
        if prior_free_route:
            sc = prior_free_group_score(pe_ada, groups_est, sess_est)
        else:
            _, sc = calibrated_consistency(pe_ada, groups_est, sess_est)
        prepared.append({"adabn_net": adabn_net, "Xe": Xe, "Xt": Xt, "p_ada": pt_ada, "score": sc})
    scores = np.array([p["score"] for p in prepared])
    order = np.argsort(-scores, kind="stable")
    return prepared, order


def run_subject(s: int, ds, sub_char_pos: dict[int, np.ndarray], results: Path, ckpt_root: Path,
                device: torch.device, seed: int) -> None:
    # Final sentinel check (if the last method exists, skip entire subject)
    if (results / "gtp_online_v2_stream" / "loso" / f"seed{seed}" / "folds" / f"sub{s:02d}.json").exists():
        return

    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    model_cfg = dict(cfg["model"], pool2=2)
    tcfg = dict(cfg["training"]["loso"])
    raw_experts = get_or_train_9experts(s, ds, model_cfg, tcfg, device, seed, ckpt_root)

    est_m = (ds.subject == s) & np.isin(ds.session, EST_SESSIONS)
    te_m = (ds.subject == s) & np.isin(ds.session, TEST_SESSIONS)
    X_est, g_est, s_est = ds.X[est_m], ds.group[est_m], ds.session[est_m]
    X_te = ds.X[te_m]

    def done(name: str) -> bool:
        return (results / name / "loso" / f"seed{seed}" / "folds" / f"sub{s:02d}.json").exists()

    # ------------------------------------------------------------------
    # Patch 1: Generic No-Group TTA & Component/Sensitivity Ablations
    # ------------------------------------------------------------------
    p1_needed = any(not done(m) for m in (
        "gtp_tta_tent", "gtp_tta_shot", "gtp_tta_single_pl",
        "gtp_ablate_no_ema", "gtp_ablate_no_grp_kd",
        "gtp_ablate_top1", "gtp_ablate_top5", "gtp_ablate_top9",
        "gtp_ablate_q25", "gtp_ablate_q45", "gtp_bal_conf",
    ))
    log_bits = []
    if p1_needed:
        prep_bal, ord_bal = prepare_experts(raw_experts, X_est, g_est, s_est, X_te, device, prior_free_route=False)
        full_e = prep_bal[0]

        if not done("gtp_tta_tent"):
            p_tent = run_tent(full_e["adabn_net"], full_e["Xe"], full_e["Xt"], seed)
            a = save_loso(results, "gtp_tta_tent", seed, s, ds, te_m, p_tent, {"method": "TENT_BN_entropy"})
            log_bits.append(f"tent={100*a:.1f}%")

        if not done("gtp_tta_shot"):
            p_shot = run_shot(full_e["adabn_net"], full_e["Xe"], full_e["Xt"], seed)
            a = save_loso(results, "gtp_tta_shot", seed, s, ds, te_m, p_shot, {"method": "SHOT_IM_centroid"})
            log_bits.append(f"shot={100*a:.1f}%")

        if not done("gtp_tta_single_pl"):
            # Every trial is its own singleton group -> exact 1-variable ablation removing repetition groups!
            _, p_spl = co_rapl_distill_general(
                [prep_bal[k] for k in ord_bal[:3]], np.arange(len(g_est)), s_est, device, seed,
                epochs=20, distill_epochs=15, q_frac=0.35, ema_anchor=0.20, grp_kd_w=0.60, mode="sym",
            )
            a = save_loso(results, "gtp_tta_single_pl", seed, s, ds, te_m, p_spl, {"groups": "singleton"})
            log_bits.append(f"spl={100*a:.1f}%")

        ablations = [
            ("gtp_ablate_no_ema", 3, dict(ema_anchor=0.0, q_frac=0.35, grp_kd_w=0.60, mode="sym", div_weight=1.0)),
            ("gtp_ablate_no_grp_kd", 3, dict(ema_anchor=0.20, q_frac=0.35, grp_kd_w=0.0, mode="sym", div_weight=1.0)),
            ("gtp_ablate_top1", 1, dict(ema_anchor=0.20, q_frac=0.35, grp_kd_w=0.60, mode="sym", div_weight=1.0)),
            ("gtp_ablate_top5", 5, dict(ema_anchor=0.20, q_frac=0.35, grp_kd_w=0.60, mode="sym", div_weight=1.0)),
            ("gtp_ablate_top9", 9, dict(ema_anchor=0.20, q_frac=0.35, grp_kd_w=0.60, mode="sym", div_weight=1.0)),
            ("gtp_ablate_q25", 3, dict(ema_anchor=0.20, q_frac=0.25, grp_kd_w=0.60, mode="sym", div_weight=1.0)),
            ("gtp_ablate_q45", 3, dict(ema_anchor=0.20, q_frac=0.45, grp_kd_w=0.60, mode="sym", div_weight=1.0)),
        ]
        for mname, k_top, kw in ablations:
            if not done(mname):
                _, p_d = co_rapl_distill_general([prep_bal[k] for k in ord_bal[:k_top]], g_est, s_est, device, seed, **kw)
                a = save_loso(results, mname, seed, s, ds, te_m, p_d, {"top_k": k_top, **kw})
                log_bits.append(f"{mname.replace('gtp_ablate_', '')}={100*a:.1f}%")

        if not done("gtp_bal_conf"):
            prep_cf, ord_cf = prepare_experts(raw_experts, X_est, g_est, s_est, X_te, device, prior_free_route=True)
            _, p_bc = co_rapl_distill_general(
                [prep_cf[k] for k in ord_cf[:3]], g_est, s_est, device, seed,
                epochs=20, distill_epochs=15, q_frac=0.35, ema_anchor=0.20, grp_kd_w=0.60,
                mode="conf", div_weight=0.25,
            )
            a = save_loso(results, "gtp_bal_conf", seed, s, ds, te_m, p_bc, {"mode": "conf", "ratio": 0.50})
            log_bits.append(f"bal_conf={100*a:.1f}%")

    # ------------------------------------------------------------------
    # Patch 2: Class-Imbalanced Free-Spelling Robustness (60:40 & 70:30)
    # ------------------------------------------------------------------
    est_indices = np.flatnonzero(est_m)
    maj_cls = s % 2  # alternate majority class across subjects to remove any global sign bias
    for tag, ratio in (("60", 0.60), ("70", 0.70)):
        m_sym, m_conf = f"gtp_imbal{tag}_sym", f"gtp_imbal{tag}_conf"
        if done(m_sym) and done(m_conf):
            continue
        sub_idx = subsample_imbalanced_indices(est_indices, ds.y, ds.group, ds.session, ratio, maj_cls,
                                               7000 + 100 * seed + s + int(tag))
        X_im, g_im, s_im = ds.X[sub_idx], ds.group[sub_idx], ds.session[sub_idx]
        actual_maj = float((ds.y[sub_idx] == maj_cls).mean())

        if not done(m_sym):
            p_is, o_is = prepare_experts(raw_experts, X_im, g_im, s_im, X_te, device, prior_free_route=False)
            _, pr_s = co_rapl_distill_general(
                [p_is[k] for k in o_is[:3]], g_im, s_im, device, seed,
                epochs=20, distill_epochs=15, q_frac=0.35, ema_anchor=0.20, grp_kd_w=0.60, mode="sym", div_weight=1.0,
            )
            a = save_loso(results, m_sym, seed, s, ds, te_m, pr_s,
                          {"mode": "sym", "target_ratio": ratio, "actual_maj_ratio": round(actual_maj, 4),
                           "maj_cls": maj_cls, "n_trials": int(len(sub_idx))})
            log_bits.append(f"im{tag}s={100*a:.1f}%")

        if not done(m_conf):
            p_ic, o_ic = prepare_experts(raw_experts, X_im, g_im, s_im, X_te, device, prior_free_route=True)
            _, pr_c = co_rapl_distill_general(
                [p_ic[k] for k in o_ic[:3]], g_im, s_im, device, seed,
                epochs=20, distill_epochs=15, q_frac=0.35, ema_anchor=0.20, grp_kd_w=0.60, mode="conf", div_weight=0.25,
            )
            a = save_loso(results, m_conf, seed, s, ds, te_m, pr_c,
                          {"mode": "conf", "target_ratio": ratio, "actual_maj_ratio": round(actual_maj, 4),
                           "maj_cls": maj_cls, "n_trials": int(len(sub_idx))})
            log_bits.append(f"im{tag}c={100*a:.1f}%")

    # ------------------------------------------------------------------
    # Patch 3: Upgraded Converged Causal Online Block-Streaming Speller
    # ------------------------------------------------------------------
    if not done("gtp_online_v2_stream"):
        sub_m = ds.subject == s
        sub_indices = np.flatnonzero(sub_m)
        cpos_sub = sub_char_pos[s]
        sess_sub = ds.session[sub_m]
        global_char = (sess_sub - 1) * 16 + cpos_sub

        stream_prob = np.zeros(int(sub_m.sum()), dtype=np.float32)
        block_accs = []
        adapt_times_ms = []

        for b_idx in range(12):
            c_start, c_end = b_idx * 8, (b_idx + 1) * 8
            blk_local = (global_char >= c_start) & (global_char < c_end)
            X_blk = ds.X[sub_indices[blk_local]]

            if b_idx == 0:
                e0 = raw_experts[0]
                Xb_t = torch.from_numpy(((X_blk - e0["mu"][:, None]) / e0["sd"][:, None]).astype(np.float32)).to(device)
                with torch.no_grad():
                    p_blk = torch.softmax(e0["net"](Xb_t), 1)[:, 1].cpu().numpy()
            else:
                # Causal rolling window of up to 48 recent unlabelled characters, pooled normalization (no split half-sessions!)
                c_min = max(0, c_start - 48)
                hist_idx = sub_indices[(global_char >= c_min) & (global_char < c_start)]
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                s0 = r1s._PACE_SLEPT_MS
                t0 = time.perf_counter()

                # Pass uniform session id 0 into prepare_experts & pooled_sym so rolling window is calibrated cohesively
                hist_sess_pooled = np.zeros(len(hist_idx), dtype=np.int64)
                prep_o, ord_o = prepare_experts(raw_experts, ds.X[hist_idx], ds.group[hist_idx],
                                                hist_sess_pooled, X_blk, device, prior_free_route=False)
                n_tr = len(hist_idx)
                bs_o = 128 if n_tr >= 480 else 64
                lr_o = 6e-4 if bs_o == 128 else 5e-4
                _, p_blk = co_rapl_distill_general(
                    [prep_o[k] for k in ord_o[:3]], ds.group[hist_idx], hist_sess_pooled, device, seed + b_idx,
                    epochs=18, distill_epochs=12, q_frac=0.35, ema_anchor=0.20, grp_kd_w=0.60,
                    mode="pooled_sym", div_weight=1.0, bs=bs_o, lr=lr_o,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_ms = max(1.0, (time.perf_counter() - t0) * 1000.0 - (r1s._PACE_SLEPT_MS - s0))
                adapt_times_ms.append(t_ms)

            stream_prob[blk_local] = p_blk
            y_blk = ds.y[sub_indices[blk_local]]
            block_accs.append(round(float(((p_blk > 0.5) == y_blk).mean()), 4))

        info_s = {
            "block_accs_8char": block_accs,
            "mean_adapt_ms": round(float(np.mean(adapt_times_ms)), 1),
            "p95_adapt_ms": round(float(np.percentile(adapt_times_ms, 95)), 1),
        }
        a_all = save_loso(results, "gtp_online_v2_stream", seed, s, ds, sub_m, stream_prob, info_s)
        s46_local = np.isin(sess_sub, TEST_SESSIONS)
        a_s46 = save_loso(results, "gtp_online_v2_s46", seed, s, ds, te_m, stream_prob[s46_local], info_s)
        log_bits.append(f"on2_all={100*a_all:.1f}% on2_s46={100*a_s46:.1f}%({info_s['mean_adapt_ms']:.0f}ms)")

    print(f"[Defense s{seed}] Sub{s:02d}: " + " ".join(log_bits), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=list(SUBJECTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-vram-gb", type=float, default=1.0, help=VRAM_HELP)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    args = ap.parse_args()

    device = resolve_device(args.device)
    limit_gpu_memory(device, args.max_vram_gb)
    data_dir = ROOT / "derivatives/preprocessed"
    ds = load_dataset(data_dir, SUBJECTS)
    sub_char_pos = load_sub_char_pos(data_dir)
    for s in args.subjects:
        run_subject(s, ds, sub_char_pos, ROOT / args.results_dir, ROOT / args.checkpoint_dir, device, args.seed)


if __name__ == "__main__":
    main()
