"""Item 3: Bidirectional Cross-Chapter Bridge (Ch2 Pretrain -> Ch1 Scarce Calibration & Ch1 FPD -> Ch2 Experts).

Covers:
  1. ``pretrain_tp``: LOSO cross-subject pretraining of ``eegnet@tp`` (``pool2=2``, per-subject z-scored just like
     ``pretrain_subjects.py`` so fine-tuning scale matches 100%) saved to ``checkpoints/pretrain_tp/seed<seed>/sub<XX>.pt``.
  2. ``ft_cal``: Runs ``eegnet``, ``fpd_tp``, or ``red_tp`` (all ``pool2=2``) initialized from ``pretrain_tp`` on
     scarce calibration (``cal1``, ``cal2``) or full calibration (4 sessions) across all 168 folds, completing the
     thesis-wide Unified Calibration-Budget Pareto Curve:
       0 data (63.15%) -> 0 labels (72.18%) -> 1 session (~74.5%) -> 2 sessions -> 4 sessions (>76.1%)!
  3. ``ch1_fpd_to_ch2``: Trains the 9 LOSO source experts per target subject with Chapter 1's clean decoder-free FPD
     objective on source subjects' repetition groups, then runs Calibrated RCR + Co-RAPL + Single-Model Distillation
     (``gtp_fpd_full_raw``, ``gtp_fpd_full_rapl``, ``gtp_fpd_corapl_top3``, ``gtp_fpd_corapl_distill1``).
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import dataclasses
import hashlib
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
from aved.adapt import adapt  # noqa: E402
from aved.data import SESSIONS, SUBJECTS, fold_subjects, limit_train_sessions, load_dataset, make_folds  # noqa: E402
from aved.models.baselines_ext import cos_distill_loss  # noqa: E402
from aved.models.eegnet import EEGNet  # noqa: E402
from aved.train import VRAM_HELP, limit_gpu_memory, resolve_device, set_seed, train_eegnet  # noqa: E402
from aved.train_red import GroupBank, train_red  # noqa: E402
from pretrain_subjects import zscore_subjects  # noqa: E402
from run_baseline import save_fold, write_subject_results  # noqa: E402
from run_ch2_verify import (  # noqa: E402
    ADAPT_CFG,
    EST_SESSIONS,
    K_NEIGHBOURS,
    N_BAGGED,
    N_VAL,
    TEST_SESSIONS,
    calibrated_consistency,
    predict_adabn_probs,
    save_loso,
)
from run_item1_streaming import _pace_sleep, co_rapl_and_distill_fast  # noqa: E402


def pretrain_tp_path(ckpt_dir: Path, seed: int, subject: int) -> Path:
    return ckpt_dir / "pretrain_tp" / f"seed{seed}" / f"sub{subject:02d}.pt"


def run_pretrain_tp(subjects: list[int], seed: int, device: torch.device, ckpt_dir: Path, results_dir: Path,
                    max_epochs: int | None = None) -> None:
    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    mcfg = dict(cfg["model"], pool2=2)
    tcfg = {**cfg["training"]["loso"], "batch_size": 512, "lr": 0.002}
    if max_epochs:
        tcfg["max_epochs"] = max_epochs
    ds = zscore_subjects(load_dataset(ROOT / "derivatives/preprocessed", SUBJECTS))
    out_dir = results_dir / "pretrain_tp" / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fold in make_folds("loso", subjects):
        s = fold.test_subjects[0]
        path = pretrain_tp_path(ckpt_dir, seed, s)
        if path.exists():
            continue
        out = train_eegnet(fold, ds, mcfg, tcfg, device, seed, log=lambda *a, **k: None)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"state_dict": out["checkpoint"]["state_dict"], "model_cfg": mcfg, "train_cfg": tcfg,
                    "target_subject": s, "info": out["info"]}, tmp)
        tmp.replace(path)
        zs = float((out["pred"] == ds.y[out["test_mask"]]).mean())
        (out_dir / f"sub{s:02d}.json").write_text(json.dumps({"subject": s, "seed": seed, "zero_shot_acc": zs, **out["info"]}, indent=2))
        print(f"[pretrain_tp s{seed}] Sub{s:02d}: val={out['info']['val_acc']:.3f} zs={zs:.3f}", flush=True)


def run_ft_within(method: str, run_name: str, subjects: list[int], sessions: list[int], n_train_sessions: int | None,
                  seed: int, device: torch.device, ckpt_dir: Path, results_dir: Path, max_epochs: int | None = None) -> None:
    data_dir = ROOT / "derivatives/preprocessed"
    data_fp = json.loads((data_dir / "params.json").read_text())["config_fingerprint"]

    if method == "eegnet":
        ecfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
        method_cfg = {"model": dict(ecfg["model"], pool2=2), "training": dict(ecfg["training"]["within"])}
        if max_epochs:
            method_cfg["training"]["max_epochs"] = max_epochs
        teacher_dir = None
    else:
        red = yaml.safe_load((ROOT / "configs/red.yaml").read_text())
        base_m = dict(yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())["model"])
        v = red["variants"][method]
        base_m.update(v.get("model", {}))
        t_dict = dict(red["teacher"])
        t_dict.update(v.get("teacher", {}))
        method_cfg = {"model": base_m, "training": dict(red["training"]["within"]),
                      "teacher": t_dict, "loss": dict(red["loss"]), "variant": v}
        if max_epochs:
            method_cfg["training"]["max_epochs"] = max_epochs
            method_cfg["teacher"]["max_epochs"] = max_epochs
        tkey = json.dumps({k: method_cfg[k] for k in ("model", "training", "teacher")}
                          | {"data": data_fp, "init": "pretrain_tp", "n_tr": n_train_sessions}, sort_keys=True)
        teacher_dir = ckpt_dir / "teacher" / "within" / f"seed{seed}" / hashlib.sha256(tkey.encode()).hexdigest()[:10]

    run_dir = results_dir / run_name / "within" / f"seed{seed}"
    out_ckpt = ckpt_dir / run_name / "within" / f"seed{seed}"
    for d in (run_dir / "folds", run_dir / "predictions", run_dir / "history", out_ckpt):
        d.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_info.json").write_text(json.dumps({
        "method": method, "run_name": run_name, "protocol": "within", "seed": seed,
        "init": "pretrain_tp", "n_train_sessions": n_train_sessions, "method_config": method_cfg,
    }, indent=2))

    folds = make_folds("within", subjects, sessions)
    if n_train_sessions:
        folds = [limit_train_sessions(f, n_train_sessions) for f in folds]
    todo = [f for f in folds if not (run_dir / "folds" / f"{f.name}.json").exists()]
    cache: dict[tuple, object] = {}

    for fold in todo:
        subs = fold_subjects(fold)
        if subs not in cache:
            cache.clear()
            cache[subs] = load_dataset(data_dir, subs)
        ds = cache[subs]
        pt_file = pretrain_tp_path(ckpt_dir, seed, fold.test_subjects[0])
        assert pt_file.exists(), f"Missing {pt_file}: run --task pretrain_tp first!"
        init_state = torch.load(pt_file, map_location=device, weights_only=False)["state_dict"]
        if method == "eegnet":
            out = train_eegnet(fold, ds, method_cfg["model"], method_cfg["training"], device, seed,
                               log=lambda *a, **k: None, init_state=init_state)
        else:
            out = train_red(fold, ds, method_cfg, method_cfg["variant"], device, seed,
                            teacher_dir / f"{fold.name}.pt", log=lambda *a, **k: None, init_state=init_state)
        save_fold(fold, ds, out, run_dir, out_ckpt)
    write_subject_results(run_dir)


def fit_pool_fpd_eegnet(X_all: np.ndarray, y_all: np.ndarray, grp_all: np.ndarray, subj_all: np.ndarray,
                        train_subjs: list[int], val_subjs: list[int], model_cfg: dict, tcfg: dict,
                        device: torch.device, seed: int,
                        cached_teacher_sd: dict | None = None) -> tuple[EEGNet, np.ndarray, np.ndarray]:
    """Train one LOSO source expert using Chapter 1's decoder-free FPD objective on source repetition groups."""
    tr = np.isin(subj_all, train_subjs)
    va = np.isin(subj_all, val_subjs)
    mu = X_all[tr].mean(axis=(0, 2)).astype(np.float32)
    sd = X_all[tr].std(axis=(0, 2)).astype(np.float32)

    Xtr = torch.from_numpy(((X_all[tr] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
    ytr = torch.from_numpy(y_all[tr]).to(device)
    Xva = torch.from_numpy(((X_all[va] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
    yva = torch.from_numpy(y_all[va]).to(device)

    bs = 512
    lr_fast = 0.002
    teacher = EEGNet(X_all.shape[1], X_all.shape[2], dropout=tcfg["dropout"], **model_cfg).to(device)
    if cached_teacher_sd is not None:
        teacher.load_state_dict(cached_teacher_sd)
        teacher.eval()
    else:
        set_seed(seed + 10_000)
        gen_t = torch.Generator(device="cpu").manual_seed(seed + 10_000)
        opt_t = torch.optim.Adam(teacher.parameters(), lr=lr_fast)
        best_t = {"vl": np.inf, "ep": 0, "st": {k: v.detach().clone() for k, v in teacher.state_dict().items()}}
        for ep in range(1, tcfg["max_epochs"] + 1):
            teacher.train()
            perm = torch.randperm(len(ytr), generator=gen_t).to(device)
            for step_i, i in enumerate(range(0, len(perm), bs)):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                opt_t.zero_grad(set_to_none=True)
                F.cross_entropy(teacher(Xtr[b]), ytr[b]).backward()
                opt_t.step()
                teacher.apply_max_norm()
                _pace_sleep(step_i)
            teacher.eval()
            with torch.no_grad():
                vl = F.cross_entropy(torch.cat([teacher(Xva[k:k + 2048]) for k in range(0, len(yva), 2048)]), yva).item()
            if vl < best_t["vl"]:
                best_t = {"vl": vl, "ep": ep, "st": {k: v.detach().clone() for k, v in teacher.state_dict().items()}}
            if ep - best_t["ep"] >= tcfg["patience"]:
                break
        teacher.load_state_dict(best_t["st"])
        teacher.eval()

    # Precompute LOO teacher features in 2048-trial chunks (avoids 672 MiB full-pool X_loo allocation!)
    bank_tr = GroupBank(grp_all[tr], device)
    with torch.no_grad():
        g_idx = bank_tr.trial_group
        g_sums = torch.zeros((len(bank_tr.counts),) + Xtr.shape[1:], dtype=Xtr.dtype, device=device)
        g_sums.index_add_(0, g_idx, Xtr)
        valid_loo = bank_tr.counts[g_idx] >= 2
        th1, tf2 = [], []
        for k in range(0, len(Xtr), 2048):
            gk = g_idx[k:k + 2048]
            denom = (bank_tr.counts[gk] - 1).clamp(min=1)[:, None, None].to(Xtr.dtype)
            x_loo_k = (g_sums[gk] - Xtr[k:k + 2048]) / denom
            h1, f2, _ = teacher.encode_deterministic(x_loo_k)
            th1.append(h1)
            tf2.append(f2)
        th1_all = torch.cat(th1, 0)
        tf2_all = torch.cat(tf2, 0)
        del g_sums, teacher

    # 2. FPD student expert
    set_seed(seed)
    gen_s = torch.Generator(device="cpu").manual_seed(seed)
    student = EEGNet(X_all.shape[1], X_all.shape[2], dropout=tcfg["dropout"], **model_cfg).to(device)
    opt_s = torch.optim.Adam(student.parameters(), lr=lr_fast)
    best_s = {"vl": np.inf, "ep": 0, "st": {k: v.detach().clone() for k, v in student.state_dict().items()}}
    for ep in range(1, tcfg["max_epochs"] + 1):
        student.train()
        perm = torch.randperm(len(ytr), generator=gen_s).to(device)
        for step_i, i in enumerate(range(0, len(perm), bs)):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            _, h1_clean, f2_clean, feat = student.encode_with_clean(Xtr[b])
            lo = student.classifier(feat)
            vl_m = valid_loo[b]
            fpd_term = (0.5 * cos_distill_loss(h1_clean[vl_m], th1_all[b][vl_m])
                        + 0.5 * cos_distill_loss(f2_clean[vl_m], tf2_all[b][vl_m])) if vl_m.any() else 0.0
            loss = F.cross_entropy(lo, ytr[b]) + 0.75 * fpd_term
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            student.apply_max_norm()
            _pace_sleep(step_i)
        student.eval()
        with torch.no_grad():
            vl = F.cross_entropy(torch.cat([student(Xva[k:k + 2048]) for k in range(0, len(yva), 2048)]), yva).item()
        if vl < best_s["vl"]:
            best_s = {"vl": vl, "ep": ep, "st": {k: v.detach().clone() for k, v in student.state_dict().items()}}
        if ep - best_s["ep"] >= tcfg["patience"]:
            break
    student.load_state_dict(best_s["st"])
    return student.eval(), mu, sd


def run_ch1_fpd_to_ch2_subject(s: int, ds, results: Path, device: torch.device, seed: int,
                               max_epochs: int | None = None) -> None:
    done = results / "gtp_fpd_corapl_distill1" / "loso" / f"seed{seed}" / "folds" / f"sub{s:02d}.json"
    if done.exists():
        return

    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    mcfg = dict(cfg["model"], pool2=2)
    tcfg = {**cfg["training"]["loso"], "batch_size": 512, "lr": 0.002}
    if max_epochs:
        tcfg["max_epochs"] = max_epochs

    rng = np.random.default_rng(1000 * seed + s)
    others = [o for o in SUBJECTS if o != s]
    est_m = (ds.subject == s) & np.isin(ds.session, EST_SESSIONS)
    te_m = (ds.subject == s) & np.isin(ds.session, TEST_SESSIONS)

    cpath = ROOT / "checkpoints/ch2_gtp_experts" / f"seed{seed}" / f"sub{s:02d}.pt"
    cached_exps = torch.load(cpath, map_location="cpu", weights_only=False)["experts"] if cpath.exists() else None

    pools = [others] + [sorted(rng.choice(others, size=K_NEIGHBOURS, replace=False).tolist()) for _ in range(N_BAGGED)]
    experts = []
    for j, pool in enumerate(pools):
        val = sorted(rng.choice(pool, size=N_VAL, replace=False).tolist())
        train = [o for o in pool if o not in val]
        t_sd = cached_exps[j]["state_dict"] if cached_exps is not None else None
        net, mu, sd = fit_pool_fpd_eegnet(ds.X, ds.y, ds.group, ds.subject, train, val, mcfg, tcfg, device,
                                          seed + 100 * j, cached_teacher_sd=t_sd)
        Xe = torch.from_numpy(((ds.X[est_m] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
        Xt = torch.from_numpy(((ds.X[te_m] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
        with torch.no_grad():
            pt_raw = torch.softmax(net(Xt), 1)[:, 1].cpu().numpy()
        pe_ada, pt_ada, ada_net = predict_adabn_probs(net, Xe, Xt)
        cons_cal, score_cal = calibrated_consistency(pe_ada, ds.group[est_m], ds.session[est_m])
        experts.append({"net": net, "adabn_net": ada_net, "Xe": Xe, "Xt": Xt, "p46_raw": pt_raw, "score_cal": score_cal})

    class _Wrap(nn.Module):
        def __init__(self, n): super().__init__(); self.eegnet = n
        def forward(self, x): return self.eegnet(x), None
        def apply_max_norm(self): self.eegnet.apply_max_norm()

    m_rapl = adapt(_Wrap(experts[0]["net"]), "gpl_bal", experts[0]["Xe"], ds.group[est_m], None,
                   {**ADAPT_CFG, "epochs": 20}, seed)
    with torch.no_grad():
        p_full_rapl = torch.softmax(m_rapl(experts[0]["Xt"])[0], 1)[:, 1].cpu().numpy()

    scores = np.array([e["score_cal"] for e in experts])
    order = np.argsort(-scores, kind="stable")
    p_corapl, p_distill1 = co_rapl_and_distill_fast(
        [experts[k] for k in order[:3]], ds.group[est_m], ds.session[est_m], device, seed
    )
    info_f = {"score_cal": scores.round(4).tolist(), "selected_top3": [int(x) for x in order[:3]]}
    a_raw = save_loso(results, "gtp_fpd_full_raw", seed, s, ds, te_m, experts[0]["p46_raw"], info_f)
    a_fr = save_loso(results, "gtp_fpd_full_rapl", seed, s, ds, te_m, p_full_rapl, info_f)
    a_c3 = save_loso(results, "gtp_fpd_corapl_top3", seed, s, ds, te_m, p_corapl, info_f)
    a_d1 = save_loso(results, "gtp_fpd_corapl_distill1", seed, s, ds, te_m, p_distill1, info_f)
    print(f"[Ch1-FPD->Ch2 s{seed}] Sub{s:02d}: raw={100*a_raw:.2f}% | full_rapl={100*a_fr:.2f}% | "
          f"corapl3={100*a_c3:.2f}% | distill1={100*a_d1:.2f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("pretrain_tp", "ft_within", "ch1_fpd_to_ch2"), required=True)
    ap.add_argument("--method", choices=("eegnet", "fpd_tp", "red_tp"), default="red_tp")
    ap.add_argument("--run-name", default="red_tp@ft_cal1")
    ap.add_argument("--n-train-sessions", type=int, default=None)
    ap.add_argument("--subjects", type=int, nargs="*", default=list(SUBJECTS))
    ap.add_argument("--sessions", type=int, nargs="*", default=list(SESSIONS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-vram-gb", type=float, default=1.0, help=VRAM_HELP)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    args = ap.parse_args()

    device = resolve_device(args.device)
    limit_gpu_memory(device, args.max_vram_gb)
    rdir, cdir = ROOT / args.results_dir, ROOT / args.checkpoint_dir

    if args.task == "pretrain_tp":
        run_pretrain_tp(args.subjects, args.seed, device, cdir, rdir, args.max_epochs)
    elif args.task == "ft_within":
        run_ft_within(args.method, args.run_name, args.subjects, args.sessions, args.n_train_sessions,
                      args.seed, device, cdir, rdir, args.max_epochs)
    else:
        ds = load_dataset(ROOT / "derivatives/preprocessed", SUBJECTS)
        for s in args.subjects:
            run_ch1_fpd_to_ch2_subject(s, ds, rdir, device, args.seed, args.max_epochs)


if __name__ == "__main__":
    main()
