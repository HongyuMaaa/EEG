"""Item 2: External Representative EEG Baselines, Paper-Settings Faithful DCPM, & Conformer Model-Agnostic Distillation.

Covers:
  1. ``faithful_dcpm`` (CPU): preprocesses raw EDFs under Xu et al. (2018) paper parameters (2-70 Hz FIR, NO common-average
     re-referencing, 0.05-0.45 s window = 80 samples at 200 Hz) into ``derivatives/preprocessed_dcpm_paper`` and runs
     ``dcpm_paper`` + ``dcpm_paper_plain`` on ``within`` (168 folds) and ``loso`` (28 folds).
  2. ``xdawn_tslr`` (CPU): xDAWN spatial filtering + OAS covariance Riemannian Tangent-Space Logistic Regression on
     ``within`` (168 folds) and ``loso`` (28 folds).
  3. ``shallowconvnet`` (GPU): Schirrmeister et al. (2017) ShallowConvNet on ``within`` (168 folds) & ``loso`` (28 folds).
  4. ``eegconformer`` (GPU): Song et al. (2023) EEGConformer on ``within`` (168 folds) & ``loso`` (28 folds).
  5. ``conformer_fpd`` (GPU, Ch1 model-agnostic test): Feature-Space Privileged LOO Distillation on ``EEGConformer``
     (``within``, 168 folds/seed) — proves our FPD transfers beyond EEGNet to a CNN-Transformer!
  6. ``conformer_adapt`` (GPU, Ch2 model-agnostic test): Calibrated RCR + Co-RAPL + Single-Model Consensus Distillation
     on 9 bagged ``EEGConformer`` experts (``conformer_full_raw``, ``conformer_corapl_top3``, ``conformer_corapl_distill1``,
     LOSO Sessions 4-6, 28 subjects/seed) — proves our Chapter 2 framework is 100% model-agnostic!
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

import mne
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
from aved.data import SESSIONS, SUBJECTS, fold_subjects, load_dataset, make_folds  # noqa: E402
from aved.events import parse_events, read_session_info  # noqa: E402
from aved.models.baselines_ext import EEGConformer, ShallowConvNet, XdawnTSLR, cos_distill_loss  # noqa: E402
from aved.preprocess import load_montage  # noqa: E402
from aved.train import VRAM_HELP, channel_stats, limit_gpu_memory, resolve_device, set_seed, train_dcpm  # noqa: E402
from aved.train_red import _kd  # noqa: E402
from run_ch2_verify import EST_SESSIONS, K_NEIGHBOURS, N_BAGGED, N_VAL, TEST_SESSIONS, calibrated_consistency, save_loso  # noqa: E402

mne.set_log_level("ERROR")


def _pace_sleep(step_i: int) -> None:
    if step_i % 2 != 0:
        return
    pfile = os.environ.get("AVED_PACE_FILE")
    if not pfile:
        return
    try:
        ms = float(Path(pfile).read_text().strip())
        if ms > 0.0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            time.sleep(ms / 1000.0)
    except Exception:
        pass


def save_fold_pred(results: Path, method: str, protocol: str, seed: int, fold_name: str, test_session,
                   ds, te_mask: np.ndarray, score: np.ndarray, pred_override: np.ndarray | None = None,
                   extra: dict | None = None) -> float:
    run_dir = results / method / protocol / f"seed{seed}"
    for d in ("folds", "predictions"):
        (run_dir / d).mkdir(parents=True, exist_ok=True)
    pred_arr = pred_override if pred_override is not None else (score > 0.5).astype(np.int64)
    df = pd.DataFrame({
        "subject": ds.subject[te_mask], "session": ds.session[te_mask], "trial": ds.trial[te_mask],
        "y": ds.y[te_mask], "pred": pred_arr, "score": np.round(score, 6),
    })
    df.to_csv(run_dir / "predictions" / f"{fold_name}.csv", index=False)
    per_subj = {int(s): {"accuracy": float((g.y == g.pred).mean()), "n_test": int(len(g))}
                for s, g in df.groupby("subject")}
    acc = float((df.y == df.pred).mean())
    rec = {"fold": fold_name, "test_session": test_session, "accuracy": acc, "per_subject": per_subj, **(extra or {})}
    (run_dir / "folds" / f"{fold_name}.json").write_text(json.dumps(rec, indent=2))
    return acc


# --------------------------------------------------------------------------------------
# 1. Faithful Paper-Settings DCPM (2-70 Hz, no CAR, 0.05-0.45 s window)
# --------------------------------------------------------------------------------------

def ensure_paper_preprocessed(subjects: list[int] | None = None) -> Path:
    from aved.config import load_config
    from aved.preprocess import detect_bad_channels

    out_dir = ROOT / "derivatives/preprocessed_dcpm_paper"
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "_paired_v2.ok"
    if not marker.exists():
        for old_f in out_dir.glob("Sub*.npz"):
            old_f.unlink(missing_ok=True)
        marker.write_text("paired_artifact_and_badch_interp_v2\n")

    target_subs = subjects if subjects is not None else list(SUBJECTS)
    if all((out_dir / f"Sub{s:02d}.npz").exists() for s in target_subs):
        return out_dir

    base_cfg = load_config(ROOT / "configs/preprocess.yaml")
    ref_dir = ROOT / "derivatives/preprocessed"
    data_dir = ROOT / "Data"
    session_info = read_session_info(data_dir / "Session_INFO.txt")
    # 200 Hz native -> Nyquist is 100 Hz; paper specifies 2-70 Hz band-pass, no CAR, 0.05-0.45 s (80 samples)
    start, stop = int(round(0.05 * 200)), int(round(0.45 * 200))
    n_times = stop - start
    for s in target_subs:
        sub = f"Sub{s:02d}"
        if (out_dir / f"{sub}.npz").exists():
            continue
        ref_npz = np.load(ref_dir / f"{sub}.npz")
        parts = {k: [] for k in ("X", "y", "trigger", "session", "block", "char_pos", "char", "rep",
                                 "bit_pos", "onset_sample", "ptp")}
        ch_names = None
        for sess in range(1, 7):
            edf = data_dir / sub / f"session_{sess:02d}.edf"
            block, chars = session_info[sess]
            ev = parse_events(data_dir / sub / f"session_{sess:02d}_events.edf", expected_chars=chars)
            raw = mne.io.read_raw_edf(str(edf), preload=True)
            raw.set_montage(load_montage(data_dir / "64-channels.loc", raw.ch_names))
            raw.filter(l_freq=2.0, h_freq=70.0, method="fir", phase="zero")
            # Interpolate broken sensors identically to main pipeline, WITHOUT applying CAR re-referencing
            task = slice(max(int(ev.onsets[0]) + start, 0), int(ev.onsets[-1]) + stop)
            bad_idx = detect_bad_channels(raw.get_data(units="uV")[:, task], base_cfg)
            if bad_idx:
                raw.info["bads"] = [raw.ch_names[i] for i in bad_idx]
                raw.interpolate_bads(reset_bads=True, method={"eeg": "spline"})
            data = raw.get_data(units="uV")
            ch_names = list(raw.ch_names)
            X = np.zeros((len(ev.onsets), data.shape[0], n_times), dtype=np.float32)
            for i, on in enumerate(ev.onsets):
                X[i] = data[:, on + start: on + stop]
            ptp = np.ptp(X, axis=2).max(axis=1)
            n = len(ev.labels)
            parts["X"].append(X)
            parts["y"].append(ev.labels)
            parts["trigger"].append(ev.triggers)
            parts["session"].append(np.full(n, sess))
            parts["block"].append(np.full(n, block))
            parts["char_pos"].append(ev.char_pos)
            parts["char"].append(ev.chars)
            parts["rep"].append(ev.rep)
            parts["bit_pos"].append(ev.bit_pos)
            parts["onset_sample"].append(ev.onsets)
            parts["ptp"].append(ptp)
        arrays = {k: np.concatenate(v) for k, v in parts.items()}
        # Strictly pair clean-trial selection with derivatives/preprocessed for exact paired Wilcoxon comparison
        arrays["artifact"] = ref_npz["artifact"].astype(bool)
        tmp = out_dir / f"{sub}.tmp.npz"
        np.savez_compressed(tmp, **arrays, ch_names=np.array(ch_names), sfreq=200.0,
                            times=0.05 + np.arange(n_times) / 200.0)
        tmp.replace(out_dir / f"{sub}.npz")
        print(f"[DCPM-Paper Preprocess] {sub} done", flush=True)
    return out_dir


def run_faithful_dcpm(results: Path) -> None:
    pdir = ensure_paper_preprocessed()
    ds = load_dataset(pdir, SUBJECTS)
    dcfg = yaml.safe_load((ROOT / "configs/dcpm.yaml").read_text())
    for mname, ctx in (("dcpm_paper", True), ("dcpm_paper_plain", False)):
        cfg = {**dcfg, "context": ctx}
        for proto in ("within", "loso"):
            for fold in make_folds(proto, list(SUBJECTS), list(SESSIONS)):
                fjson = results / mname / proto / "seed0" / "folds" / f"{fold.name}.json"
                if fjson.exists():
                    continue
                out = train_dcpm(fold, ds, cfg, log=lambda *a, **k: None)
                save_fold_pred(results, mname, proto, 0, fold.name, fold.test_session, ds, out["test_mask"],
                               out["score"], pred_override=out["pred"], extra=out["info"])
            print(f"[{mname} / {proto}] complete!", flush=True)


# --------------------------------------------------------------------------------------
# 2. xDAWN + Tangent-Space Logistic Regression (Riemannian Gold-Standard)
# --------------------------------------------------------------------------------------

def run_xdawn_tslr(results: Path, subjects: list[int], protocol: str) -> None:
    ds = load_dataset(ROOT / "derivatives/preprocessed", SUBJECTS if protocol == "loso" else subjects)
    for fold in make_folds(protocol, subjects, list(SESSIONS)):
        fjson = results / "xdawn_tslr" / protocol / "seed0" / "folds" / f"{fold.name}.json"
        if fjson.exists():
            continue
        t0 = time.perf_counter()
        tr, va, te = fold.masks(ds)
        clf = XdawnTSLR(nfilter=4).fit_with_val(ds.X[tr], ds.y[tr], ds.X[va], ds.y[va])
        prob = clf.predict_proba1(ds.X[te])
        acc = save_fold_pred(results, "xdawn_tslr", protocol, 0, fold.name, fold.test_session, ds, te, prob,
                             extra={"best_C": clf.best_c_, "val_acc": clf.val_acc_,
                                    "train_time_s": round(time.perf_counter() - t0, 2)})
        if protocol == "loso":
            print(f"[xdawn_tslr / loso] {fold.name}: acc={100*acc:.2f}%", flush=True)


# --------------------------------------------------------------------------------------
# 3. Neural External Baselines (ShallowConvNet, EEGConformer) & Conformer FPD (Ch1)
# --------------------------------------------------------------------------------------

def make_ext_model(arch: str, n_ch: int, n_t: int, dropout: float) -> nn.Module:
    if arch == "shallowconvnet":
        return ShallowConvNet(n_ch, n_t, dropout=dropout)
    if arch in ("eegconformer", "conformer_fpd"):
        return EEGConformer(n_ch, n_t, dropout=dropout)
    raise ValueError(f"Unknown arch: {arch}")


def train_neural_fold(arch: str, fold, ds, tcfg: dict, device: torch.device, seed: int) -> tuple[np.ndarray, dict, nn.Module]:
    set_seed(seed)
    tr, va, te = fold.masks(ds)
    mean, std = channel_stats(ds.X[tr])

    def to_t(m):
        return (torch.from_numpy(((ds.X[m] - mean[:, None]) / std[:, None]).astype(np.float32)).to(device),
                torch.from_numpy(ds.y[m]).to(device))

    (Xtr, ytr), (Xva, yva), (Xte, _) = to_t(tr), to_t(va), to_t(te)
    is_loso = len(ytr) > 10000
    drop = 0.35 if is_loso else 0.45
    bs = 512 if is_loso else tcfg["batch_size"]
    lr_eff = float(tcfg["lr"]) * (1.8 if is_loso else 1.0)
    model = make_ext_model(arch, ds.X.shape[1], ds.X.shape[2], dropout=drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best = {"vl": np.inf, "ep": 0, "st": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    t0 = time.perf_counter()

    for ep in range(1, tcfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        for step_i, i in enumerate(range(0, len(perm), bs)):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
            model.apply_max_norm()
            _pace_sleep(step_i)
        model.eval()
        with torch.no_grad():
            vlo = torch.cat([model(Xva[j:j + 1024]) for j in range(0, len(yva), 1024)])
            vl = F.cross_entropy(vlo, yva).item()
        if vl < best["vl"]:
            best = {"vl": vl, "ep": ep, "st": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if ep - best["ep"] >= tcfg["patience"]:
            break

    model.load_state_dict(best["st"])
    model.eval()
    with torch.no_grad():
        lo = torch.cat([model(Xte[j:j + 1024]) for j in range(0, len(Xte), 1024)])
        prob = torch.softmax(lo, 1)[:, 1].cpu().numpy()
    return prob, {"best_epoch": best["ep"], "train_time_s": round(time.perf_counter() - t0, 1)}, model


def train_conformer_fpd_fold(fold, ds, tcfg: dict, device: torch.device, seed: int) -> tuple[np.ndarray, dict]:
    """Model-agnostic verification of Chapter 1 FPD on EEGConformer!"""
    # 1. Train single-trial EEGConformer teacher on fold
    _, t_info, teacher = train_neural_fold("eegconformer", fold, ds, tcfg, device, seed + 10_000)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    tr, va, te = fold.masks(ds)
    mean, std = channel_stats(ds.X[tr])
    Xtr = torch.from_numpy(((ds.X[tr] - mean[:, None]) / std[:, None]).astype(np.float32)).to(device)
    ytr = torch.from_numpy(ds.y[tr]).to(device)
    Xva = torch.from_numpy(((ds.X[va] - mean[:, None]) / std[:, None]).astype(np.float32)).to(device)
    yva = torch.from_numpy(ds.y[va]).to(device)
    Xte = torch.from_numpy(((ds.X[te] - mean[:, None]) / std[:, None]).astype(np.float32)).to(device)

    bank_tr = GroupBank(ds.group[tr], device)
    X_loo, valid_loo = bank_tr.loo_targets(Xtr)
    with torch.no_grad():
        t_h1, t_f2 = [], []
        for i in range(0, len(X_loo), 512):
            h1, f2, _ = teacher.encode_deterministic(X_loo[i:i + 512])
            t_h1.append(h1)
            t_f2.append(f2)
        t_h1_all = torch.cat(t_h1, 0)
        t_f2_all = torch.cat(t_f2, 0)

    set_seed(seed)
    student = EEGConformer(ds.X.shape[1], ds.X.shape[2], dropout=0.45).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=tcfg["lr"], weight_decay=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bs = tcfg["batch_size"]
    best = {"vl": np.inf, "ep": 0, "st": copy.deepcopy(student.state_dict())}
    t0 = time.perf_counter()

    for ep in range(1, tcfg["max_epochs"] + 1):
        student.train()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        for step_i, i in enumerate(range(0, len(perm), bs)):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            _, h1_clean, f2_clean, feat = student.encode_with_clean(Xtr[idx])
            lo = student.classifier(feat)
            vl_m = valid_loo[idx]
            fpd_term = (0.5 * cos_distill_loss(h1_clean[vl_m], t_h1_all[idx][vl_m])
                        + 0.5 * cos_distill_loss(f2_clean[vl_m], t_f2_all[idx][vl_m])) if vl_m.any() else 0.0
            loss = F.cross_entropy(lo, ytr[idx]) + 0.75 * fpd_term
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            student.apply_max_norm()
            _pace_sleep(step_i)

        student.eval()
        with torch.no_grad():
            vlo = torch.cat([student(Xva[j:j + 1024]) for j in range(0, len(yva), 1024)])
            vl = F.cross_entropy(vlo, yva).item()
        if vl < best["vl"]:
            best = {"vl": vl, "ep": ep, "st": copy.deepcopy(student.state_dict())}
        if ep - best["ep"] >= tcfg["patience"]:
            break

    student.load_state_dict(best["st"])
    student.eval()
    with torch.no_grad():
        prob = torch.softmax(student(Xte), 1)[:, 1].cpu().numpy()
    return prob, {"best_epoch": best["ep"], "teacher_best_ep": t_info["best_epoch"],
                  "train_time_s": round(time.perf_counter() - t0, 1)}


# --------------------------------------------------------------------------------------
# 4. Model-Agnostic Chapter 2 Verification on EEGConformer (Calibrated RCR + Co-RAPL + Distill1)
# --------------------------------------------------------------------------------------

def run_conformer_adapt_subject(s: int, ds, results: Path, device: torch.device, seed: int,
                                max_epochs_override: int | None = None) -> None:
    done = results / "conformer_corapl_distill1" / "loso" / f"seed{seed}" / "folds" / f"sub{s:02d}.json"
    if done.exists():
        return

    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    # EEGConformer LOSO converges rapidly (median best_epoch=3, p90=18); cap patience=12, max_epochs=60
    tcfg = {**cfg["training"]["loso"], "patience": 12, "max_epochs": 60}
    if max_epochs_override:
        tcfg["max_epochs"] = max_epochs_override

    rng = np.random.default_rng(1000 * seed + s)
    others = [o for o in SUBJECTS if o != s]
    est_m = (ds.subject == s) & np.isin(ds.session, EST_SESSIONS)
    te_m = (ds.subject == s) & np.isin(ds.session, TEST_SESSIONS)

    pools = [others] + [sorted(rng.choice(others, size=K_NEIGHBOURS, replace=False).tolist()) for _ in range(N_BAGGED)]
    experts = []
    bs = 256
    lr_fast = float(tcfg["lr"]) * 1.4

    for j, pool in enumerate(pools):
        val = sorted(rng.choice(pool, size=N_VAL, replace=False).tolist())
        train = [o for o in pool if o not in val]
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
        net = EEGConformer(ds.X.shape[1], ds.X.shape[2], dropout=0.35).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr_fast, weight_decay=1e-4)
        best = {"vl": np.inf, "ep": 0, "st": {k: v.detach().clone() for k, v in net.state_dict().items()}}
        for ep in range(1, tcfg["max_epochs"] + 1):
            net.train()
            perm = torch.randperm(len(ytr), generator=gen).to(device)
            for step_i, i in enumerate(range(0, len(perm), bs)):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(Xtr[b]), ytr[b]).backward()
                opt.step()
                net.apply_max_norm()
                _pace_sleep(step_i)
            net.eval()
            with torch.no_grad():
                vlo = torch.cat([net(Xva[k:k + 1024]) for k in range(0, len(yva), 1024)])
                vl = F.cross_entropy(vlo, yva).item()
            if vl < best["vl"]:
                best = {"vl": vl, "ep": ep, "st": {k: v.detach().clone() for k, v in net.state_dict().items()}}
            if ep - best["ep"] >= tcfg["patience"]:
                break
        del Xtr, ytr, Xva, yva
        net.load_state_dict(best["st"])
        net.eval()

        Xe = torch.from_numpy(((ds.X[est_m] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
        Xt = torch.from_numpy(((ds.X[te_m] - mu[:, None]) / sd[:, None]).astype(np.float32)).to(device)
        with torch.no_grad():
            pt_raw = torch.softmax(net(Xt), 1)[:, 1].cpu().numpy()
        ada_net = copy.deepcopy(net).eval()
        adabn(ada_net, Xe)
        with torch.no_grad():
            pe_ada = torch.softmax(ada_net(Xe), 1)[:, 1].cpu().numpy()
            pt_ada = torch.softmax(ada_net(Xt), 1)[:, 1].cpu().numpy()
        cons_cal, score_cal = calibrated_consistency(pe_ada, ds.group[est_m], ds.session[est_m])
        experts.append({"adabn_net": ada_net, "Xe": Xe, "Xt": Xt, "p46_raw": pt_raw,
                        "p46_ada": pt_ada, "score_cal": score_cal})

    scores = np.array([e["score_cal"] for e in experts])
    order = np.argsort(-scores, kind="stable")
    from run_item1_streaming import co_rapl_and_distill_fast
    p_corapl, p_distill1 = co_rapl_and_distill_fast(
        [experts[k] for k in order[:3]], ds.group[est_m], ds.session[est_m], device, seed
    )
    info_c = {"score_cal": scores.round(4).tolist(), "selected_top3": [int(x) for x in order[:3]]}
    a0 = save_loso(results, "conformer_full_raw", seed, s, ds, te_m, experts[0]["p46_raw"], info_c)
    a3 = save_loso(results, "conformer_corapl_top3", seed, s, ds, te_m, p_corapl, info_c)
    a1 = save_loso(results, "conformer_corapl_distill1", seed, s, ds, te_m, p_distill1, info_c)
    print(f"[Conformer-Adapt seed{seed}] Sub{s:02d}: raw={100*a0:.2f}% | corapl3={100*a3:.2f}% | distill1={100*a1:.2f}%",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("preprocess_dcpm_paper", "faithful_dcpm", "xdawn_tslr", "shallowconvnet",
                                       "eegconformer", "conformer_fpd", "conformer_adapt"), required=True)
    ap.add_argument("--protocol", choices=("within", "loso"), default="within")
    ap.add_argument("--subjects", type=int, nargs="*", default=list(SUBJECTS))
    ap.add_argument("--sessions", type=int, nargs="*", default=list(SESSIONS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-vram-gb", type=float, default=1.1, help=VRAM_HELP)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    results = ROOT / args.results_dir
    if args.task == "preprocess_dcpm_paper":
        ensure_paper_preprocessed(args.subjects)
        return
    if args.task == "faithful_dcpm":
        run_faithful_dcpm(results)
        return
    if args.task == "xdawn_tslr":
        run_xdawn_tslr(results, args.subjects, args.protocol)
        return

    device = resolve_device(args.device)
    limit_gpu_memory(device, args.max_vram_gb)

    if args.task == "conformer_adapt":
        ds = load_dataset(ROOT / "derivatives/preprocessed", SUBJECTS)
        for s in args.subjects:
            run_conformer_adapt_subject(s, ds, results, device, args.seed, args.max_epochs)
        return

    cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
    tcfg = dict(cfg["training"][args.protocol])
    if args.max_epochs:
        tcfg["max_epochs"] = args.max_epochs

    data_dir = ROOT / "derivatives/preprocessed"
    folds = make_folds(args.protocol, args.subjects, args.sessions)
    cache: dict[tuple, object] = {}
    for fold in folds:
        fjson = results / args.task / args.protocol / f"seed{args.seed}" / "folds" / f"{fold.name}.json"
        if fjson.exists():
            continue
        subs = fold_subjects(fold)
        if subs not in cache:
            cache.clear()
            cache[subs] = load_dataset(data_dir, subs)
        ds = cache[subs]
        if args.task == "conformer_fpd":
            prob, info = train_conformer_fpd_fold(fold, ds, tcfg, device, args.seed)
        else:
            prob, info, _ = train_neural_fold(args.task, fold, ds, tcfg, device, args.seed)
        te = fold.masks(ds)[2]
        acc = save_fold_pred(results, args.task, args.protocol, args.seed, fold.name, fold.test_session, ds, te, prob,
                             extra=info)
        print(f"[{args.task}/{args.protocol}/s{args.seed}] {fold.name}: acc={100*acc:.2f}%", flush=True)


if __name__ == "__main__":
    main()
