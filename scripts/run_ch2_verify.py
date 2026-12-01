"""Chapter 2 verification suite: SymEA / EA, Mutual-Information LR-MoE-v2, Calibrated RCR, and Co-RAPL Distillation.

Covers both Chapter 2 protocols with strict zero-target-label discipline:
  1. ``zero_shot`` (all 6 sessions of held-out subject s, 28 LOSO folds, paired with Round 4 eegnet / lrmoe):
       - eegnet_tp_loso      : Global norm + EEGNet(pool2=2)
       - ea_eegnet_loso      : Per-session label-free EA + EEGNet(pool2=8)   [missing WP 2-A baseline]
       - syea_eegnet_tp_loso : Per-session label-free Mirror-Equivariant EA + EEGNet(pool2=2)
       - syea_mirmix_tp_loso : SymEA + EEGNet(pool2=2) + mirror-equivariant dual-pass readout (f(x) - M_y f(Mx))/2
       - lrmoe_v2_loso       : SymEA + window-specialised latency/hemispheric experts + Mutual-Information router loss
                               (maximises batch expert entropy while minimising within-subject gate entropy, curing
                               the uniform gate collapse of Round 4)
  2. ``adapt_rcr`` (unlabelled sessions 1-3 for routing/adaptation, test on sessions 4-6, paired with Round 7/8):
       - Part A (paired on Round 7's exact global-norm EEGNet(pool2=8) bagged pools):
           * rcr_cal_top3         : AdaBN + median-calibrated log-odds SNR router (fixes prob > 0.5 threshold bias)
           * rcr_corapl_top3      : Calibrated RCR + Collaborative Ensemble RAPL (consensus pseudo-labels + EMA anchor)
           * rcr_corapl_distill1  : Distils adapted top-3 ensemble on sessions 1-3 into 1 single EEGNet for inference
       - Part B (upgraded SymEA + EEGNet(pool2=2) bagged pools, identical subject draws):
           * syea_tp_full, syea_tp_uniform, syea_tp_cal_top1, syea_tp_cal_top3, syea_tp_full_rapl,
             syea_tp_corapl_top3, syea_tp_corapl_distill1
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from aved.adapt import adabn, adapt  # noqa: E402
from aved.data import SESSIONS, SUBJECTS, load_dataset, make_folds  # noqa: E402
from aved.ea import apply_ea, ea_whitener, sym_channel_stats, sym_ea_whitener  # noqa: E402
from aved.models.eegnet import EEGNet  # noqa: E402
from aved.models.lrmoe import MIRROR_PAIRS, mirror_index  # noqa: E402
from aved.train import VRAM_HELP, limit_gpu_memory, resolve_device, set_seed  # noqa: E402
from aved.train_red import GroupBank, _kd  # noqa: E402
from pilot_adaptation import ADAPT_CFG  # noqa: E402
from run_est_routing import AdaptView, save as save_loso  # noqa: E402
from run_oracle_routing import K_NEIGHBOURS, N_VAL  # noqa: E402

if os.name == "nt":
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

EST_SESSIONS, TEST_SESSIONS = (1, 2, 3), (4, 5, 6)
N_BAGGED = 8


def _pace_sleep(step_i: int) -> None:
    if step_i % 2 != 0:
        return
    p = os.environ.get("AVED_PACE_FILE")
    if not p:
        return
    try:
        ms = float(Path(p).read_text().strip())
        if ms > 0.0:
            time.sleep(ms / 1000.0)
    except Exception:
        pass


# ----------------------------------------------------------------------------------------------
# Label-free per-session EA / SymEA dataset alignment (strictly causal per session, zero leakage)
# ----------------------------------------------------------------------------------------------

def align_dataset_per_session(ds, mode: str) -> np.ndarray:
    """Align each (subject, session) block independently using its ~480 unlabelled trials."""
    if mode == "none":
        return ds.X.copy()
    X_out = np.empty_like(ds.X)
    for s in np.unique(ds.subject):
        for sess in np.unique(ds.session[ds.subject == s]):
            m = (ds.subject == s) & (ds.session == sess)
            if mode == "ea":
                W, mu = ea_whitener(ds.X[m], reg=0.01)
            elif mode == "syea":
                W, mu = sym_ea_whitener(ds.X[m], ds.ch_names, reg=0.01)
            else:
                raise ValueError(mode)
            X_out[m] = apply_ea(ds.X[m], W, mu)
    return X_out


# ----------------------------------------------------------------------------------------------
# Fixed LR-MoE-v2 with window-masked latency experts and Mutual-Information subject routing
# ----------------------------------------------------------------------------------------------

class WindowedExpert(nn.Module):
    """Expert specialised by stream ('anti', 'sym', 'full') and soft temporal window (t_center, t_width)."""

    def __init__(self, kind: str, t_range: tuple[int, int] | None, n_channels: int, n_times: int, **eegnet_kw):
        super().__init__()
        self.kind = kind
        self.net = EEGNet(n_channels, n_times, **eegnet_kw)
        if t_range is None:
            mask = torch.ones(n_times)
        else:
            lo, hi = t_range
            t = torch.arange(n_times, dtype=torch.float32)
            # Smooth raised-cosine taper (4 samples) around [lo, hi]
            mask = torch.sigmoid((t - lo) / 2.0) * torch.sigmoid((hi - t) / 2.0)
            mask = mask / mask.mean().clamp(min=1e-4)
        self.register_buffer("tmask", mask.view(1, 1, n_times))

    def forward(self, x: torch.Tensor, xa: torch.Tensor, xs: torch.Tensor, xm: torch.Tensor) -> torch.Tensor:
        if self.kind == "anti":
            # Equivariant dual-pass on full SymEA-aligned x and Mx: avoids rank-deficient zero-midline BN collapse!
            # Flip class-0 and class-1 logits of Mx so logits(Mx) == flip(logits(x)) identically.
            lo_pos = self.net(x * self.tmask)
            # Evaluate mirrored input without double-counting BN running stats during training
            was_train = self.net.training
            if was_train:
                for m in self.net.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
            lo_mir = self.net(xm * self.tmask)
            if was_train:
                for m in self.net.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.train()
            return 0.5 * (lo_pos + lo_mir.flip(dims=[1]))
        inp = xs if self.kind == "sym" else x
        return self.net(inp * self.tmask)


class MILRMoE(nn.Module):
    """Fixed LR-MoE with SymEA inputs, physiological + learned descriptors, and MI specialisation."""

    def __init__(self, ch_names: list[str], n_times: int, sfreq: float, **eegnet_kw):
        super().__init__()
        C = len(ch_names)
        self.register_buffer("mirror", torch.as_tensor(mirror_index(ch_names)))
        left = [ch_names.index(a) for a, _ in MIRROR_PAIRS]
        right = [ch_names.index(b) for _, b in MIRROR_PAIRS]
        self.register_buffer("left", torch.as_tensor(left))
        self.register_buffer("right", torch.as_tensor(right))
        self.register_buffer("occ", torch.as_tensor([ch_names.index(c) for c in ("O1", "OZ", "O2")]))
        self.n_windows = 5
        self.f10 = int(round(10.0 * n_times / sfreq))
        # Genuine latency windows covering early (50-190ms: 0..28), mid (110-250ms: 12..40), late (180-340ms: 26..58)
        specs = [
            ("anti", (0, 30)), ("anti", (12, 42)), ("anti", (26, 58)),
            ("sym", (0, 36)), ("sym", (20, 58)),
            ("full", None),
        ]
        self.kinds = [f"{k}_{ 'all' if r is None else f'{r[0]}_{r[1]}' }" for k, r in specs]
        self.experts = nn.ModuleList([WindowedExpert(k, r, C, n_times, **eegnet_kw) for k, r in specs])
        n_desc = 2 * self.n_windows + 3
        self.router = nn.Sequential(
            nn.BatchNorm1d(n_desc),
            nn.Linear(n_desc, 32),
            nn.ELU(),
            nn.Linear(32, len(specs)),
        )

    def streams(self, x: torch.Tensor):
        xm = x[:, self.mirror]
        return (x - xm) * 0.5, (x + xm) * 0.5, xm

    def descriptors(self, x: torch.Tensor, xa: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        chunks_a = torch.tensor_split(xa.pow(2).mean(1), self.n_windows, dim=-1)
        chunks_s = torch.tensor_split(xs.pow(2).mean(1), self.n_windows, dim=-1)
        ea = torch.stack([c.mean(-1) for c in chunks_a], 1)
        es = torch.stack([c.mean(-1) for c in chunks_s], 1)
        ratio = torch.log(ea.sum(1) + 1e-6) - torch.log(es.sum(1) + 1e-6)
        pl, pr = x[:, self.left].pow(2).mean((1, 2)), x[:, self.right].pow(2).mean((1, 2))
        lr = (torch.log(pl + 1e-6) - torch.log(pr + 1e-6)).abs()
        a10 = torch.fft.rfft(x[:, self.occ], dim=-1)[..., self.f10].abs().mean(1)
        return torch.cat([torch.log(ea + 1e-6), torch.log(es + 1e-6), ratio[:, None], lr[:, None],
                          torch.log(a10 + 1e-6)[:, None]], 1)

    def forward(self, x: torch.Tensor, override_gates: torch.Tensor | None = None):
        xa, xs, xm = self.streams(x)
        g = torch.softmax(self.router(self.descriptors(x, xa, xs)), dim=1) if override_gates is None else override_gates
        # Mixture of probabilities (Jacobs et al. 1991) avoids logit-scale domination
        out_logits = torch.stack([e(x, xa, xs, xm) for e in self.experts], dim=1)   # (B, K, 2)
        probs = (g[:, :, None] * torch.softmax(out_logits, dim=-1)).sum(dim=1)
        logits = torch.log(probs.clamp(min=1e-7))
        return logits, g, out_logits

    def apply_max_norm(self) -> None:
        for e in self.experts:
            e.net.apply_max_norm()


# ----------------------------------------------------------------------------------------------
# Zero-shot LOSO runner
# ----------------------------------------------------------------------------------------------

ZERO_SHOT_METHODS = ("eegnet_tp_loso", "ea_eegnet_loso", "syea_eegnet_tp_loso", "syea_mirmix_tp_loso",
                     "symnorm_mirmix_tp_loso", "lrmoe_v2_loso")


def run_zero_shot_fold(method: str, s: int, ds, X_aligned: dict[str, np.ndarray], device: torch.device, seed: int):
    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    model_cfg = dict(cfg["model"])
    tcfg = dict(cfg["training"]["loso"])
    if int(os.environ.get("AVED_CH2_MAX_EPOCHS", "0")) > 0:
        tcfg["max_epochs"] = int(os.environ["AVED_CH2_MAX_EPOCHS"])
    if "tp" in method or method == "lrmoe_v2_loso":
        model_cfg["pool2"] = 2

    fold = make_folds("loso", [s])[0]
    tr, va, te = fold.masks(ds)

    if method == "eegnet_tp_loso":
        mu, sd = ds.X[tr].mean(axis=(0, 2)), ds.X[tr].std(axis=(0, 2))
        X = torch.from_numpy(((ds.X - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
    elif method in ("symnorm_mirmix_tp_loso", "lrmoe_v2_loso"):
        # Global mirror-symmetric channel stats from training subjects: preserves V1/MT+ physical leadfield AND exact mirror equivariance M!
        mu, sd = sym_channel_stats(ds.X[tr], ds.ch_names)
        X = torch.from_numpy(((ds.X - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
    elif method == "ea_eegnet_loso":
        X = torch.from_numpy(X_aligned["ea"]).to(device)
    else:
        X = torch.from_numpy(X_aligned["syea"]).to(device)
    y = torch.from_numpy(ds.y).to(device)
    subj = torch.from_numpy(ds.subject).to(device)
    itr, iva, ite = (torch.as_tensor(np.flatnonzero(m), device=device) for m in (tr, va, te))

    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mirror_idx = torch.as_tensor(mirror_index(ds.ch_names), device=device)
    use_mirmix = "mirmix" in method

    if method == "lrmoe_v2_loso":
        model = MILRMoE(ds.ch_names, X.shape[2], ds.sfreq, dropout=tcfg["dropout"], **model_cfg).to(device)
    else:
        model = EEGNet(X.shape[1], X.shape[2], dropout=tcfg["dropout"], **model_cfg).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    best = {"vl": np.inf, "ep": 0, "st": copy.deepcopy(model.state_dict())}

    for ep in range(1, tcfg["max_epochs"] + 1):
        model.train()
        perm = itr[torch.randperm(len(itr), generator=gen).to(device)]
        for step_i, i in enumerate(range(0, len(perm), tcfg["batch_size"])):
            b = perm[i:i + tcfg["batch_size"]]
            if len(b) < 2:
                continue
            xb, yb, sb = X[b], y[b], subj[b]
            if use_mirmix:
                flip = torch.rand(len(b), generator=gen).to(device) < 0.5
                xb = torch.where(flip[:, None, None], xb[:, mirror_idx], xb)
                yb = torch.where(flip, 1 - yb, yb)
            opt.zero_grad(set_to_none=True)
            if method == "lrmoe_v2_loso":
                lo, g, exp_lo = model(xb)
                loss = F.nll_loss(lo, yb)
                # Mutual-Information subject routing: maximise H(mean_batch(g)), minimise mean_s H(mean_s(g))
                gm = g.mean(0)
                K = g.shape[1]
                l_lb = (gm * torch.log(gm * K + 1e-8)).sum()                   # >= 0, 0 iff uniform across batch
                s_ents, s_vars = [], []
                for su in torch.unique(sb):
                    gs = g[sb == su]
                    gsm = gs.mean(0)
                    s_ents.append(-(gsm * torch.log(gsm + 1e-8)).sum() / np.log(K))
                    s_vars.append(gs.var(0, unbiased=False).sum())
                loss = loss + 0.25 * l_lb + 0.15 * torch.stack(s_ents).mean() + 0.05 * torch.stack(s_vars).mean()
            else:
                loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            model.apply_max_norm()
            _pace_sleep(step_i)

        model.eval()
        with torch.no_grad():
            if method == "lrmoe_v2_loso":
                vlo = torch.cat([model(X[iva][j:j + 1024])[0] for j in range(0, len(iva), 1024)])
                vl = F.nll_loss(vlo, y[iva]).item()
            elif use_mirmix:
                vlo = torch.cat([
                    0.5 * (model(X[iva][j:j + 1024]) + model(X[iva][j:j + 1024][:, mirror_idx]).flip(dims=[1]))
                    for j in range(0, len(iva), 1024)
                ])
                vl = F.cross_entropy(vlo, y[iva]).item()
            else:
                vlo = torch.cat([model(X[iva][j:j + 1024]) for j in range(0, len(iva), 1024)])
                vl = F.cross_entropy(vlo, y[iva]).item()
        if vl < best["vl"]:
            best = {"vl": vl, "ep": ep, "st": copy.deepcopy(model.state_dict())}
        if ep - best["ep"] >= tcfg["patience"]:
            break

    model.load_state_dict(best["st"])
    model.eval()
    extra = {"best_epoch": best["ep"]}
    with torch.no_grad():
        xte = X[ite]
        if method == "lrmoe_v2_loso":
            gs = torch.cat([model(xte[j:j + 1024])[1] for j in range(0, len(xte), 1024)])
            gm = gs.mean(0, keepdim=True)
            lo_subj = torch.cat([
                model(xte[j:j + 1024], override_gates=gm.expand(len(xte[j:j + 1024]), -1))[0]
                for j in range(0, len(xte), 1024)
            ])
            prob = torch.exp(lo_subj)[:, 1].cpu().numpy()
            ent = float(-(gm * torch.log(gm + 1e-8)).sum().item() / np.log(gs.shape[1]))
            extra.update(mean_gate=gm[0].cpu().numpy().round(4).tolist(), norm_gate_entropy=round(ent, 4), expert_kinds=model.kinds)
        elif use_mirmix:
            lo = torch.cat([
                0.5 * (model(xte[j:j + 1024]) + model(xte[j:j + 1024][:, mirror_idx]).flip(dims=[1]))
                for j in range(0, len(xte), 1024)
            ])
            prob = torch.softmax(lo, 1)[:, 1].cpu().numpy()
        else:
            lo = torch.cat([model(xte[j:j + 1024]) for j in range(0, len(xte), 1024)])
            prob = torch.softmax(lo, 1)[:, 1].cpu().numpy()
    return te, prob, extra


# ----------------------------------------------------------------------------------------------
# Calibrated RCR + Collaborative Ensemble RAPL + Single-Model Test-Time Distillation
# ----------------------------------------------------------------------------------------------

def calibrated_consistency(prob: np.ndarray, groups: np.ndarray, sessions: np.ndarray) -> tuple[float, float]:
    """Return ``(cons_cal, snr_score)`` after per-session median calibration of single-trial predictions.

    Fixes Round 7's uncalibrated ``(prob > 0.5)`` bug: an expert with strong AUC whose probabilities are shifted to
    [0.55, 0.95] on an unadapted subject previously scored ~0.50; comparing against per-session median restores
    shift invariance. ``snr_score`` measures between-group vs within-group log-odds separation.
    """
    q = np.clip(prob, 1e-4, 1.0 - 1e-4)
    lo = np.log(q) - np.log(1.0 - q)
    df = pd.DataFrame({"p": prob, "lo": lo, "g": groups, "s": sessions})
    # Center log-odds per session (label-free balance prior: each session is 240/240)
    df["lo_c"] = df.groupby("s")["lo"].transform(lambda v: v - np.median(v))
    gm = df.groupby("g").agg(lo_g=("lo_c", "mean"), s=("s", "first"))
    gm["lab"] = gm.groupby("s")["lo_g"].transform(lambda v: (v > v.median()).astype(int))
    pl = gm["lab"].loc[groups].to_numpy()
    pred_cal = (df["lo_c"].to_numpy() > 0.0).astype(int)
    cons_cal = float((pred_cal == pl).mean())
    # Continuous repetition consistency: variance explained by repetition groups
    var_total = float(np.var(df["lo_c"].to_numpy())) + 1e-8
    var_group = float(np.var(gm["lo_g"].loc[groups].to_numpy()))
    r2_rep = var_group / var_total
    return cons_cal, 0.7 * cons_cal + 0.3 * r2_rep


@torch.no_grad()
def predict_adabn_probs(net: EEGNet, Xe: torch.Tensor, Xt: torch.Tensor) -> tuple[np.ndarray, np.ndarray, EEGNet]:
    """Clone ``net``, adapt BatchNorm running stats on unlabelled ``Xe``, return ``(p_est, p_test, adapted_net)``."""
    m = copy.deepcopy(net).eval()
    adabn(m, Xe)
    pe = torch.cat([torch.softmax(m(Xe[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xe), 2048)]).cpu().numpy()
    pt = torch.cat([torch.softmax(m(Xt[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt), 2048)]).cpu().numpy()
    return pe, pt, m


def co_rapl_and_distill(
    top_experts: list[dict],
    groups_est: np.ndarray,
    sess_est: np.ndarray,
    model_cfg: dict,
    device: torch.device,
    seed: int,
    epochs: int = 20,
    q_frac: float = 0.35,
    ema_anchor: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Collaborative Ensemble RAPL across ``top_experts`` + distillation into 1 single EEGNet.

    1. All selected experts start from AdaBN on ``Xe``; initial ensemble group probabilities ``gp_init`` act as an
       EMA anchor (weight ``ema_anchor``) to prevent confirmation-bias drift on low-SNR subjects.
    2. At each epoch, consensus group probabilities ``gp = (1 - a) * mean_m gp_m + a * gp_init`` select balanced
       top/bottom ``q_frac`` groups per session, jointly updating all ``top_experts`` encoders (classifier frozen).
    3. ``distill1``: a single fresh EEGNet (initialised from top-1 expert) is trained on ``Xe`` to match the
       repetition-denoised ensemble group consensus + trial logits, giving 1x single-model test inference.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    bank = GroupBank(groups_est, device)
    gidx = bank.trial_group
    _, first = np.unique(groups_est, return_index=True)
    group_sess = torch.as_tensor(sess_est[first], device=device)

    models = []
    opts = []
    for e in top_experts:
        m = copy.deepcopy(e["adabn_net"]).to(device).eval()
        params = [p for n, p in m.named_parameters() if not n.startswith("classifier")]
        for p in m.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        models.append(m)
        opts.append(torch.optim.Adam(params, lr=5e-4))

    @torch.no_grad()
    def ensemble_group_p1() -> torch.Tensor:
        ps = []
        for m, e in zip(models, top_experts):
            m.eval()
            Xe = e["Xe"]
            p = torch.cat([torch.softmax(m(Xe[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xe), 2048)])
            ps.append(p)
        p_mean = torch.stack(ps, 0).mean(0)
        gp = torch.zeros(len(bank.counts), device=device).index_add_(0, gidx, p_mean) / bank.counts.float()
        return gp

    gp_init = ensemble_group_p1()
    bs = 64
    n_trials = len(groups_est)

    for ep in range(epochs):
        gp_cur = (1.0 - ema_anchor) * ensemble_group_p1() + ema_anchor * gp_init
        lab = torch.zeros(len(gp_cur), dtype=torch.long, device=device)
        gkeep = torch.zeros(len(gp_cur), dtype=torch.bool, device=device)
        for s_id in torch.unique(group_sess):
            g_in_s = torch.nonzero(group_sess == s_id).flatten()
            order = g_in_s[torch.argsort(gp_cur[g_in_s])]
            q = min(int(round(q_frac * len(order))), len(order) // 2)
            if q > 0:
                lab[order[-q:]] = 1
                gkeep[order[:q]] = True
                gkeep[order[-q:]] = True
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
                loss = F.cross_entropy(lo[kb], pseudo[b][kb]) + div
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                m.apply_max_norm()
            _pace_sleep(step_i)

    with torch.no_grad():
        corapl_test_probs = []
        ens_est_logits = []
        for m, e in zip(models, top_experts):
            m.eval()
            Xt, Xe = e["Xt"], e["Xe"]
            pt = torch.cat([torch.softmax(m(Xt[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt), 2048)]).cpu().numpy()
            le = torch.cat([m(Xe[i:i + 2048]) for i in range(0, len(Xe), 2048)])
            corapl_test_probs.append(pt)
            ens_est_logits.append(le)
        corapl_prob = np.mean(corapl_test_probs, axis=0)
        mean_est_logits = torch.stack(ens_est_logits, 0).mean(0)
        # Repetition-averaged group consensus logits on Xe (centred per session so class balance is exact)
        grp_logits = torch.zeros(len(bank.counts), 2, device=device).index_add_(0, gidx, mean_est_logits) / bank.counts[:, None].float()
        grp_diff = grp_logits[:, 1] - grp_logits[:, 0]
        for s_id in torch.unique(group_sess):
            gs = group_sess == s_id
            grp_diff[gs] = grp_diff[gs] - grp_diff[gs].median()
        clean_grp_logits = torch.stack([-0.5 * grp_diff, 0.5 * grp_diff], dim=1)[gidx]

    # Single-model distillation onto top-1 expert's input space (1 single EEGNet at test time!)
    Xe0, Xt0 = top_experts[0]["Xe"], top_experts[0]["Xt"]
    single = copy.deepcopy(models[0]).to(device)
    for p in single.parameters():
        p.requires_grad_(True)
    opt_s = torch.optim.Adam(single.parameters(), lr=5e-4)
    tau = 2.0
    for ep in range(15):
        single.eval()   # preserve adapted BN statistics, avoid small-set BN drift
        perm = torch.randperm(n_trials, generator=gen).to(device)
        for step_i, i in enumerate(range(0, n_trials, bs)):
            b = perm[i:i + bs]
            lo = single(Xe0[b])
            loss = (
                0.6 * (tau ** 2) * _kd(lo, clean_grp_logits[b], tau)
                + 0.4 * (tau ** 2) * _kd(lo, mean_est_logits[b], tau)
            )
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            single.apply_max_norm()
            _pace_sleep(step_i)

    single.eval()
    with torch.no_grad():
        distill_prob = torch.cat([torch.softmax(single(Xt0[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt0), 2048)]).cpu().numpy()
    return corapl_prob, distill_prob


def fit_pool_eegnet(X_all: np.ndarray, y_all: np.ndarray, subj_all: np.ndarray, ch_names: list[str], train_subjs, val_subjs,
                    model_cfg: dict, tcfg: dict, device: torch.device, seed: int, norm_mode: str):
    tr = np.isin(subj_all, train_subjs)
    va = np.isin(subj_all, val_subjs)
    if norm_mode == "global":
        mu, sd = X_all[tr].mean(axis=(0, 2)), X_all[tr].std(axis=(0, 2))
        X = torch.from_numpy(((X_all - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
    elif norm_mode == "sym_global":
        mu, sd = sym_channel_stats(X_all[tr], ch_names)
        X = torch.from_numpy(((X_all - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
    else:
        X = torch.from_numpy(X_all).to(device)
    y = torch.from_numpy(y_all).to(device)
    itr, iva = (torch.as_tensor(np.flatnonzero(m), device=device) for m in (tr, va))

    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = EEGNet(X.shape[1], X.shape[2], dropout=tcfg["dropout"], **model_cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=tcfg["lr"])
    best = {"vl": np.inf, "ep": 0, "st": copy.deepcopy(net.state_dict())}
    for ep in range(1, tcfg["max_epochs"] + 1):
        net.train()
        perm = itr[torch.randperm(len(itr), generator=gen).to(device)]
        for step_i, i in enumerate(range(0, len(perm), tcfg["batch_size"])):
            b = perm[i:i + tcfg["batch_size"]]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(X[b]), y[b]).backward()
            opt.step()
            net.apply_max_norm()
            _pace_sleep(step_i)
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(torch.cat([net(X[iva][j:j + 1024]) for j in range(0, len(iva), 1024)]), y[iva]).item()
        if vl < best["vl"]:
            best = {"vl": vl, "ep": ep, "st": copy.deepcopy(net.state_dict())}
        if ep - best["ep"] >= tcfg["patience"]:
            break
    net.load_state_dict(best["st"])
    return net.eval(), X


def run_adapt_rcr_subject(backbone: str, s: int, ds, X_syea: np.ndarray, results: Path, device: torch.device, seed: int):
    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    model_cfg = dict(cfg["model"])
    tcfg = dict(cfg["training"]["loso"])
    if int(os.environ.get("AVED_CH2_MAX_EPOCHS", "0")) > 0:
        tcfg["max_epochs"] = int(os.environ["AVED_CH2_MAX_EPOCHS"])
    if backbone == "syea_tp":
        model_cfg["pool2"] = 2
        X_base = X_syea
        norm_mode = "none"
        prefix = "syea_tp"
    elif backbone == "global_tp":
        model_cfg["pool2"] = 2
        X_base = ds.X
        norm_mode = "global"
        prefix = "gtp_rcr"
    else:
        X_base = ds.X
        norm_mode = "global"
        prefix = "rcr_v2"

    done_marker = results / f"{prefix}_corapl_distill1" / "loso" / f"seed{seed}" / "folds" / f"sub{s:02d}.json"
    if done_marker.exists():
        return

    rng = np.random.default_rng(1000 * seed + s)          # identical draws to Round 7 & Round 8!
    others = [o for o in SUBJECTS if o != s]
    est_m = (ds.subject == s) & np.isin(ds.session, EST_SESSIONS)
    te_m = (ds.subject == s) & np.isin(ds.session, TEST_SESSIONS)
    ie = torch.as_tensor(np.flatnonzero(est_m), device=device)
    it = torch.as_tensor(np.flatnonzero(te_m), device=device)

    pools = [others] + [sorted(rng.choice(others, size=K_NEIGHBOURS, replace=False).tolist()) for _ in range(N_BAGGED)]
    experts = []
    for j, pool in enumerate(pools):
        val = sorted(rng.choice(pool, size=N_VAL, replace=False).tolist())
        train = [o for o in pool if o not in val]
        net, X_norm = fit_pool_eegnet(X_base, ds.y, ds.subject, ds.ch_names, train, val, model_cfg, tcfg, device, seed + 100 * j, norm_mode)
        Xe, Xt = X_norm[ie].clone(), X_norm[it].clone()
        del X_norm
        if device.type == "cuda":
            torch.cuda.empty_cache()
        with torch.no_grad():
            pe_raw = torch.cat([torch.softmax(net(Xe[k:k + 2048]), 1)[:, 1] for k in range(0, len(Xe), 2048)]).cpu().numpy()
            pt_raw = torch.cat([torch.softmax(net(Xt[k:k + 2048]), 1)[:, 1] for k in range(0, len(Xt), 2048)]).cpu().numpy()
        pe_ada, pt_ada, adabn_net = predict_adabn_probs(net, Xe, Xt)
        cons_cal, score_cal = calibrated_consistency(pe_ada, ds.group[est_m], ds.session[est_m])
        experts.append({
            "net": net, "adabn_net": adabn_net, "Xe": Xe, "Xt": Xt,
            "p46_raw": pt_raw, "p46_ada": pt_ada,
            "cons_cal": cons_cal, "score_cal": score_cal,
            "acc46_ada": float(((pt_ada > 0.5) == ds.y[te_m]).mean()),
        })

    scores = np.array([e["score_cal"] for e in experts])
    order = np.argsort(-scores, kind="stable")

    # Standard single-expert RAPL on full model for clean ablation
    class _Wrap(nn.Module):
        def __init__(self, n): super().__init__(); self.eegnet = n
        def forward(self, x): return self.eegnet(x), None
        def apply_max_norm(self): self.eegnet.apply_max_norm()

    m_full_rapl = adapt(_Wrap(experts[0]["net"]), "gpl_bal", experts[0]["Xe"], ds.group[est_m], None,
                        {**ADAPT_CFG, "epochs": 20}, seed)
    with torch.no_grad():
        Xt0 = experts[0]["Xt"]
        p_full_rapl = torch.cat([torch.softmax(m_full_rapl(Xt0[i:i + 2048])[0], 1)[:, 1] for i in range(0, len(Xt0), 2048)]).cpu().numpy()

    p_corapl_top3, p_distill1 = co_rapl_and_distill(
        [experts[k] for k in order[:3]], ds.group[est_m], ds.session[est_m], model_cfg, device, seed
    )

    P_ada = np.stack([e["p46_ada"] for e in experts])
    outputs = {
        f"{prefix}_full_raw": experts[0]["p46_raw"],
        f"{prefix}_full_adabn": P_ada[0],
        f"{prefix}_uniform_adabn": P_ada.mean(0),
        f"{prefix}_cal_top1": P_ada[order[0]],
        f"{prefix}_cal_top3": P_ada[order[:3]].mean(0),
        f"{prefix}_oracle": P_ada[int(np.argmax([e["acc46_ada"] for e in experts]))],
        f"{prefix}_full_rapl": p_full_rapl,
        f"{prefix}_corapl_top3": p_corapl_top3,
        f"{prefix}_corapl_distill1": p_distill1,
    }
    info = {
        "score_cal": scores.round(4).tolist(),
        "cons_cal": [round(e["cons_cal"], 4) for e in experts],
        "selected_top3": [int(x) for x in order[:3]],
    }
    accs = {name: save_loso(results, name, seed, s, ds, te_m, p, info) for name, p in outputs.items()}
    print(f"[{prefix} seed{seed}] Sub{s:02d}: " + " | ".join(f"{k[len(prefix)+1:]}={100*v:.2f}%" for k, v in accs.items()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("zero_shot", "adapt_rcr"), required=True)
    ap.add_argument("--method", choices=ZERO_SHOT_METHODS, help="for --mode zero_shot")
    ap.add_argument("--backbone", choices=("eegnet_p8", "global_tp", "syea_tp"), default="eegnet_p8", help="for --mode adapt_rcr")
    ap.add_argument("--subjects", type=int, nargs="*", default=list(SUBJECTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-epochs", type=int, default=None, help="override max_epochs for smoke testing")
    ap.add_argument("--max-vram-gb", type=float, default=1.4, help=VRAM_HELP)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    os.environ["AVED_CH2_MAX_EPOCHS"] = str(args.max_epochs or 0)

    device = resolve_device(args.device)
    limit_gpu_memory(device, args.max_vram_gb)
    results = ROOT / args.results_dir
    ds = load_dataset(ROOT / "derivatives/preprocessed", SUBJECTS)

    if args.mode == "zero_shot":
        assert args.method is not None, "--method required for --mode zero_shot"
        need_ea = args.method == "ea_eegnet_loso"
        need_syea = args.method in ("syea_eegnet_tp_loso", "syea_mirmix_tp_loso")
        X_aligned = {}
        if need_ea:
            X_aligned["ea"] = align_dataset_per_session(ds, "ea")
        if need_syea:
            X_aligned["syea"] = align_dataset_per_session(ds, "syea")
        run_dir = results / args.method / "loso" / f"seed{args.seed}"
        for d in ("folds", "predictions"):
            (run_dir / d).mkdir(parents=True, exist_ok=True)
        for s in args.subjects:
            fjson = run_dir / "folds" / f"sub{s:02d}.json"
            if fjson.exists():
                continue
            t0 = time.time()
            te, prob, extra = run_zero_shot_fold(args.method, s, ds, X_aligned, device, args.seed)
            acc = save_loso(results, args.method, args.seed, s, ds, te, prob, {**extra, "train_time_s": round(time.time() - t0, 1)})
            print(f"[{args.method} seed{args.seed}] Sub{s:02d}: acc={100*acc:.2f}% ({time.time()-t0:.1f}s) {extra}", flush=True)
    else:
        X_syea = align_dataset_per_session(ds, "syea") if args.backbone == "syea_tp" else np.empty(0, dtype=np.float32)
        for s in args.subjects:
            run_adapt_rcr_subject(args.backbone, s, ds, X_syea, results, device, args.seed)


if __name__ == "__main__":
    main()
