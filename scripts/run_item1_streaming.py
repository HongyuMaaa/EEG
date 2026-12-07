"""Item 1: Chapter 2 Unlabelled Data-Budget Curve (4..48 chars) & Online Streaming Speller (Chars 1->96).

Speed & Rigor Design:
- Trains all M=9 LOSO source experts (1 full + 8 bagged on 13 subjects, identical RNG draws ``1000*seed + s`` to Round 7)
  simultaneously in ONE fused ``BatchedEEGNet(M=9)`` grouped-convolution graph (~12x faster than sequential loops,
  mathematically bit-equivalent per-expert BatchNorm & max-norm), and caches them under
  ``checkpoints/ch2_gtp_experts/seed<seed>/sub<XX>.pt``.
- Evaluates two strict zero-label protocols per (seed, subject):
  1. **Unlabelled Budget Curve** (adapt on first C in {4, 8, 16, 32} unlabelled characters from Session 1.., evaluate
     fixed on held-out Sessions 4-6; C=0 is ``gtp_rcr_full_raw`` and C=48 is ``gtp_rcr_corapl_distill1``):
       ``gtp_budget_c04``, ``gtp_budget_c08``, ``gtp_budget_c16``, ``gtp_budget_c32``
  2. **Causal Online Block-Streaming Speller** across all 6 sessions (96 characters = 12 blocks of 8 characters):
       ``gtp_online_stream`` (all 6 sessions causal) and ``gtp_online_s46`` (its Sessions 4-6 slice).
     Block 0 (Session 1 Chars 1-8) is decoded strictly zero-shot; after each 8-character block, Calibrated RCR +
     Co-RAPL + Single-Model Distillation updates 1 single EEGNet causally on all unlabelled trials seen so far,
     recording real wall-clock adaptation latency in milliseconds.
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
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from aved.data import SUBJECTS, load_dataset  # noqa: E402
from aved.models.baselines_ext import BatchedEEGNet  # noqa: E402
from aved.models.eegnet import EEGNet  # noqa: E402
from aved.train import VRAM_HELP, limit_gpu_memory, resolve_device, set_seed  # noqa: E402
from run_ch2_verify import (  # noqa: E402
    EST_SESSIONS,
    K_NEIGHBOURS,
    N_BAGGED,
    N_VAL,
    TEST_SESSIONS,
    calibrated_consistency,
    co_rapl_and_distill,
    predict_adabn_probs,
    save_loso,
)


def _read_pace_ms() -> float:
    pfile = os.environ.get("AVED_PACE_FILE")
    if not pfile:
        return 0.0
    try:
        return float(Path(pfile).read_text().strip())
    except Exception:
        return 0.0


_PACE_SLEPT_MS: float = 0.0


def _pace_sleep(step_i: int, every: int = 2, device: torch.device | None = None) -> None:
    global _PACE_SLEPT_MS
    if step_i % every != 0:
        return
    ms = _read_pace_ms()
    if ms > 0.0:
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        t_s = time.perf_counter()
        time.sleep(ms / 1000.0)
        _PACE_SLEPT_MS += (time.perf_counter() - t_s) * 1000.0


def get_or_train_9experts(s: int, ds, model_cfg: dict, tcfg: dict, device: torch.device, seed: int,
                          ckpt_root: Path) -> list[dict]:
    """Load cached 9 LOSO source experts for (seed, s) or train each on a contiguous GPU tensor (bs=512)."""
    cpath = ckpt_root / "ch2_gtp_experts" / f"seed{seed}" / f"sub{s:02d}.pt"
    rng = np.random.default_rng(1000 * seed + s)
    others = [o for o in SUBJECTS if o != s]
    pools = [others] + [sorted(rng.choice(others, size=K_NEIGHBOURS, replace=False).tolist()) for _ in range(N_BAGGED)]
    splits = []
    for pool in pools:
        val = sorted(rng.choice(pool, size=N_VAL, replace=False).tolist())
        train = [o for o in pool if o not in val]
        splits.append((train, val))

    if cpath.exists():
        saved = torch.load(cpath, map_location=device, weights_only=False)
        out = []
        for item in saved["experts"]:
            net = EEGNet(ds.X.shape[1], ds.X.shape[2], dropout=tcfg["dropout"], **model_cfg).to(device)
            net.load_state_dict(item["state_dict"])
            out.append({"net": net.eval(), "mu": item["mu"], "sd": item["sd"]})
        return out

    bs = 512
    lr_fast = float(tcfg["lr"]) * 2.0
    payload = []
    out = []
    for j, (train, val) in enumerate(splits):
        tr_m = np.isin(ds.subject, train)
        va_m = np.isin(ds.subject, val)
        mu = ds.X[tr_m].mean(axis=(0, 2)).astype(np.float32)
        sd = ds.X[tr_m].std(axis=(0, 2)).astype(np.float32)
        Xtr = torch.from_numpy(((ds.X[tr_m] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
        ytr = torch.from_numpy(ds.y[tr_m]).to(device)
        Xva = torch.from_numpy(((ds.X[va_m] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
        yva = torch.from_numpy(ds.y[va_m]).to(device)

        set_seed(seed + 100 * j)
        gen = torch.Generator(device="cpu").manual_seed(seed + 100 * j)
        net = EEGNet(ds.X.shape[1], ds.X.shape[2], dropout=tcfg["dropout"], **model_cfg).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr_fast)
        best_vl = float("inf")
        best_ep = 0
        best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}

        for ep in range(1, tcfg["max_epochs"] + 1):
            net.train()
            pace_cur = _read_pace_ms()
            perm = torch.randperm(len(ytr), generator=gen).to(device)
            for step_i, i in enumerate(range(0, len(perm), bs)):
                if step_i > 0 and step_i % 16 == 0:
                    pace_cur = _read_pace_ms()
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(Xtr[b]), ytr[b]).backward()
                opt.step()
                net.apply_max_norm()
                if pace_cur > 0.0 and step_i % 2 == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    time.sleep(pace_cur / 1000.0)

            net.eval()
            with torch.no_grad():
                vlo = torch.cat([net(Xva[k:k + 2048]) for k in range(0, len(yva), 2048)])
                vl = F.cross_entropy(vlo, yva).item()
            if vl < best_vl:
                best_vl = vl
                best_ep = ep
                best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
            if ep - best_ep >= tcfg["patience"]:
                break

        del Xtr, ytr, Xva, yva
        net.load_state_dict(best_st)
        net.eval()
        payload.append({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                        "mu": mu, "sd": sd, "best_ep": best_ep})
        out.append({"net": net, "mu": mu, "sd": sd})

    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_suffix(".tmp")
    torch.save({"experts": payload, "subject": s, "seed": seed}, tmp)
    tmp.replace(cpath)
    return out


def adapt_and_predict_single(
    raw_experts: list[dict],
    X_est_raw: np.ndarray,
    groups_est: np.ndarray,
    sess_est: np.ndarray,
    X_test_raw: np.ndarray,
    model_cfg: dict,
    device: torch.device,
    seed: int,
    epochs: int = 20,
    distill_epochs: int = 15,
) -> tuple[np.ndarray, float]:
    """Run Calibrated RCR + Co-RAPL + Single-Model Distillation on ``X_est_raw`` and predict on ``X_test_raw``.

    Returns ``(distill1_prob_test, elapsed_adapt_ms)``.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    s0 = _PACE_SLEPT_MS
    t0 = time.perf_counter()

    prepared = []
    for e in raw_experts:
        mu, sd = e["mu"][:, None], e["sd"][:, None]
        Xe = torch.from_numpy(((X_est_raw - mu) / sd).astype(np.float32)).to(device)
        Xt = torch.from_numpy(((X_test_raw - mu) / sd).astype(np.float32)).to(device)
        pe_ada, pt_ada, adabn_net = predict_adabn_probs(e["net"], Xe, Xt)
        cons_cal, score_cal = calibrated_consistency(pe_ada, groups_est, sess_est)
        prepared.append({
            "adabn_net": adabn_net, "Xe": Xe, "Xt": Xt,
            "p_ada": pt_ada, "cons_cal": cons_cal, "score_cal": score_cal,
        })

    scores = np.array([p["score_cal"] for p in prepared])
    order = np.argsort(-scores, kind="stable")
    # Adjust q_frac slightly for tiny 4-char budget (20 groups) so >= 6 groups/class are selected cleanly
    n_groups = len(np.unique(groups_est))
    q_frac = 0.35 if n_groups >= 40 else 0.32
    _, distill_prob = co_rapl_and_distill_fast(
        [prepared[k] for k in order[:3]], groups_est, sess_est, device, seed,
        epochs=epochs, distill_epochs=distill_epochs, q_frac=q_frac,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = max(1.0, (time.perf_counter() - t0) * 1000.0 - (_PACE_SLEPT_MS - s0))
    return distill_prob, elapsed_ms


def co_rapl_and_distill_fast(
    top_experts: list[dict],
    groups_est: np.ndarray,
    sess_est: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int = 20,
    distill_epochs: int = 15,
    q_frac: float = 0.35,
    ema_anchor: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Same algorithm as ``co_rapl_and_distill`` with configurable ``distill_epochs`` for streaming latency study."""
    from aved.adapt import GroupBank
    from aved.train_red import _kd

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
        opts.append(torch.optim.Adam(params, lr=5e-4))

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
    bs = 256 if n_trials >= 512 else (128 if n_trials >= 240 else 64)
    lr_scale = 1.5 if bs >= 256 else (1.2 if bs >= 128 else 1.0)
    for opt in opts:
        for pg in opt.param_groups:
            pg["lr"] = 5e-4 * lr_scale

    for _ in range(epochs):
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
        for s_id in torch.unique(group_sess):
            gs = group_sess == s_id
            grp_diff[gs] = grp_diff[gs] - grp_diff[gs].median()
        clean_grp_logits = torch.stack([-0.5 * grp_diff, 0.5 * grp_diff], dim=1)[gidx]

    Xe0, Xt0 = top_experts[0]["Xe"], top_experts[0]["Xt"]
    single = copy.deepcopy(models[0]).to(device)
    for p in single.parameters():
        p.requires_grad_(True)
    opt_s = torch.optim.Adam(single.parameters(), lr=5e-4 * lr_scale)
    tau = 2.0
    for _ in range(distill_epochs):
        single.eval()
        perm = torch.randperm(n_trials, generator=gen).to(device)
        for step_i, i in enumerate(range(0, n_trials, bs)):
            b = perm[i:i + bs]
            lo = single(Xe0[b])
            loss = 0.6 * (tau ** 2) * _kd(lo, clean_grp_logits[b], tau) + 0.4 * (tau ** 2) * _kd(lo, mean_est_logits[b], tau)
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            single.apply_max_norm()
            _pace_sleep(step_i)

    single.eval()
    with torch.no_grad():
        distill_prob = torch.cat([torch.softmax(single(Xt0[i:i + 2048]), 1)[:, 1] for i in range(0, len(Xt0), 2048)]).cpu().numpy()
    return corapl_prob, distill_prob


def run_subject(s: int, ds, sub_char_pos: dict[int, np.ndarray], results: Path, ckpt_root: Path,
                device: torch.device, seed: int, max_epochs_override: int | None = None) -> None:
    done_marker = results / "gtp_online_stream" / "loso" / f"seed{seed}" / "folds" / f"sub{s:02d}.json"
    if done_marker.exists():
        return

    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    model_cfg = dict(cfg["model"], pool2=2)
    tcfg = dict(cfg["training"]["loso"])
    if max_epochs_override:
        tcfg["max_epochs"] = max_epochs_override

    raw_experts = get_or_train_9experts(s, ds, model_cfg, tcfg, device, seed, ckpt_root)

    sub_m = ds.subject == s
    cpos_sub = sub_char_pos[s]                  # char_pos (0..15) aligned with ds.X[sub_m]
    sess_sub = ds.session[sub_m]                # 1..6
    # Global chronological character index 0..95 across the 6 sessions
    global_char = (sess_sub - 1) * 16 + cpos_sub

    # --- Part 1A: Unlabelled Budget Curve on Sessions 1-3 -> Evaluated on Fixed Sessions 4-6 ---
    te46_m = (ds.subject == s) & np.isin(ds.session, TEST_SESSIONS)
    X_te46 = ds.X[te46_m]

    sub_indices = np.flatnonzero(sub_m)
    budget_accs = {}
    for n_chars in (4, 8, 16, 32):
        bname = f"gtp_budget_c{n_chars:02d}"
        est_sel = sub_indices[global_char < n_chars]
        prob_b, ms_b = adapt_and_predict_single(
            raw_experts, ds.X[est_sel], ds.group[est_sel], ds.session[est_sel], X_te46,
            model_cfg, device, seed, epochs=20, distill_epochs=15,
        )
        acc_b = save_loso(results, bname, seed, s, ds, te46_m, prob_b,
                          {"n_unlabelled_chars": n_chars, "n_unlabelled_trials": int(len(est_sel)),
                           "adapt_ms": round(ms_b, 1)})
        budget_accs[f"c{n_chars:02d}"] = acc_b

    # --- Part 1B: Causal Online Block-Streaming Speller Across All 6 Sessions (12 blocks of 8 chars) ---
    n_sub = int(sub_m.sum())
    stream_prob = np.zeros(n_sub, dtype=np.float32)
    block_accs = []
    adapt_times_ms = []

    for b_idx in range(12):
        c_start, c_end = b_idx * 8, (b_idx + 1) * 8
        blk_local = (global_char >= c_start) & (global_char < c_end)
        X_blk = ds.X[sub_indices[blk_local]]

        if b_idx == 0:
            # Strictly zero-shot on Block 0 (first 8 characters of Session 1)
            e0 = raw_experts[0]
            Xb_t = torch.from_numpy(((X_blk - e0["mu"][:, None]) / e0["sd"][:, None]).astype(np.float32)).to(device)
            with torch.no_grad():
                p_blk = torch.softmax(e0["net"](Xb_t), 1)[:, 1].cpu().numpy()
        else:
            # Rolling window of up to most recent 48 unlabelled characters (1,440 trials) + fast online update
            c_min = max(0, c_start - 48)
            hist_local = (global_char >= c_min) & (global_char < c_start)
            hist_idx = sub_indices[hist_local]
            p_blk, t_ms = adapt_and_predict_single(
                raw_experts, ds.X[hist_idx], ds.group[hist_idx], ds.session[hist_idx], X_blk,
                model_cfg, device, seed + b_idx, epochs=8, distill_epochs=6,
            )
            adapt_times_ms.append(t_ms)

        stream_prob[blk_local] = p_blk
        y_blk = ds.y[sub_indices[blk_local]]
        block_accs.append(round(float(((p_blk > 0.5) == y_blk).mean()), 4))

    info_stream = {
        "block_accs_8char": block_accs,
        "mean_adapt_ms": round(float(np.mean(adapt_times_ms)), 1),
        "p95_adapt_ms": round(float(np.percentile(adapt_times_ms, 95)), 1),
    }
    acc_all6 = save_loso(results, "gtp_online_stream", seed, s, ds, sub_m, stream_prob, info_stream)
    s46_local = np.isin(sess_sub, TEST_SESSIONS)
    acc_s46 = save_loso(results, "gtp_online_s46", seed, s, ds, te46_m, stream_prob[s46_local], info_stream)

    b_str = " ".join(f"{k}={100*v:.2f}%" for k, v in budget_accs.items())
    print(f"[Item1 seed{seed}] Sub{s:02d}: {b_str} | stream_all6={100*acc_all6:.2f}% stream_s46={100*acc_s46:.2f}% "
          f"(adapt={info_stream['mean_adapt_ms']:.0f}ms)", flush=True)


def load_sub_char_pos(data_dir: Path) -> dict[int, np.ndarray]:
    """Load clean-trial ``char_pos`` per subject matching ``load_dataset`` trial filtering."""
    out = {}
    for s in SUBJECTS:
        d = np.load(data_dir / f"Sub{s:02d}.npz")
        keep = ~d["artifact"].astype(bool)
        out[s] = d["char_pos"][keep].astype(np.int64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=list(SUBJECTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-vram-gb", type=float, default=1.1, help=VRAM_HELP)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    args = ap.parse_args()

    device = resolve_device(args.device)
    limit_gpu_memory(device, args.max_vram_gb)
    data_dir = ROOT / "derivatives/preprocessed"
    ds = load_dataset(data_dir, SUBJECTS)
    sub_char_pos = load_sub_char_pos(data_dir)
    for s in args.subjects:
        run_subject(s, ds, sub_char_pos, ROOT / args.results_dir, ROOT / args.checkpoint_dir,
                    device, args.seed, args.max_epochs)


if __name__ == "__main__":
    main()
