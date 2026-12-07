"""Chapter 1 training: averaged-input teacher and RED student variants for one fold.

Teacher: EEGNet trained on k-trial averages of an averaging group (same subject, session, character
and bit position: identical label and neighbouring-trial context). New random subsets are drawn
every epoch; k is sampled from ``k_set``. Trained once per fold and cached; all variants share it.

Student losses (switched on per variant, see configs/red.yaml):
    ce        cross-entropy on the single-trial label (always on)
    n2n       ||recon(x) - a||^2 + beta * ||P recon(x) - P a||^2, where a is the leave-one-out
              average of x's group (never contains x; noise independent of x), or the subject's
              class-mean ERP for target 'class_mean'; P maps channels to left-minus-right
              hemisphere differences of the mirror pairs
    critic    CE(teacher(recon(x)), y) + tau^2 KL(softmax(teacher(recon(x))/tau) || softmax(student(x)/tau)):
              the frozen teacher judges the student's own reconstruction, and its verdict on that
              reachable signal is distilled into the student's classifier
    kd_naive  tau^2 KL(softmax(teacher(a)/tau) || softmax(student(x)/tau)): classic distillation from
              the teacher's view of the averaged signal (ablation; expected to transfer poorly)

Controls: a variant may override teacher settings (``teacher`` key: e.g. k_set [1] = teacher trained on
single trials; train: false = randomly initialised frozen teacher), and ``avg_aug`` trains the plain
EEGNet on single trials plus random k-trial averages (cross-entropy only, no teacher).
"""

from __future__ import annotations

import copy
import ctypes
import math
import os
import time
from pathlib import Path

if os.name == "nt":
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Dataset, Fold, SESSIONS
from .models.eegnet import EEGNet
from .models.red import REDStudent
from .train import channel_stats, set_seed

MIRROR_PAIRS = [("P7", "P8"), ("P5", "P6"), ("P3", "P4"), ("P1", "P2"), ("PO7", "PO8"),
                ("PO5", "PO6"), ("PO3", "PO4"), ("O1", "O2"), ("CB1", "CB2")]


# ----------------------------------------------------------------------------------------------
# averaging groups
# ----------------------------------------------------------------------------------------------

class GroupBank:
    """Members of each averaging group as a padded (G, M) index matrix into a trial array."""

    def __init__(self, group: np.ndarray, device: torch.device):
        ids, inv, counts = np.unique(group, return_inverse=True, return_counts=True)
        M = counts.max()
        members = np.full((len(ids), M), -1)
        order = np.argsort(inv, kind="stable")
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        for g, (s, c) in enumerate(zip(starts, counts)):
            members[g, :c] = order[s:s + c]
        self.members = torch.as_tensor(members, device=device)
        self.counts = torch.as_tensor(counts, device=device)
        self.trial_group = torch.as_tensor(inv, device=device)

    def sample_averages(self, X: torch.Tensor, y: torch.Tensor, k_set, gen: torch.Generator):
        """One random k-subset average per group with >= 2 members; k ~ uniform(k_set), capped at group size."""
        ok = self.counts >= 2
        members, counts = self.members[ok], self.counts[ok]
        G, M = members.shape
        dev = members.device
        k_choices = torch.as_tensor(k_set, device=dev)
        k = k_choices[torch.randint(len(k_set), (G,), generator=gen).to(dev)]
        k = torch.minimum(k, counts)
        keys = torch.rand(G, M, generator=gen).to(dev).masked_fill(members < 0, 2.0)
        rank = keys.argsort(1).argsort(1)
        w = (rank < k[:, None]).float() / k[:, None]
        Xm = X[members.clamp(min=0)]                                   # (G, M, C, T)
        return torch.einsum("gm,gmct->gct", w, Xm), y[members[:, 0]]

    def loo_targets(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Leave-one-out group average for every trial, and a validity mask (group size >= 2)."""
        sums = torch.zeros((len(self.counts),) + X.shape[1:], device=X.device).index_add_(0, self.trial_group, X)
        n = self.counts[self.trial_group].float()
        valid = n >= 2
        loo = (sums[self.trial_group] - X) / (n - 1).clamp(min=1)[:, None, None]
        return loo, valid


def fixed_averages(X: torch.Tensor, y: torch.Tensor, bank: GroupBank, k: int, seed: int, draws: int = 1):
    gen = torch.Generator().manual_seed(seed)
    outs = [bank.sample_averages(X, y, [k], gen) for _ in range(draws)]
    return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])


def sample_ivrm_batch(Xtr: torch.Tensor, bank: GroupBank, b: torch.Tensor, gen: torch.Generator,
                      p_mix: float = 0.5, theta_max: float = math.pi / 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Iso-Variance Repetition Mixing (IVRM) for batch indices ``b``.

    For each trial i in b (with probability ``p_mix`` and group size >= 3):
      - pick a random sibling j != i from the same repetition group G;
      - draw angle theta ~ Uniform(0, theta_max);
      - form x_mix = cos(theta)*x_i + sin(theta)*x_j (noise covariance invariant: cos^2 + sin^2 = 1);
      - compute Leave-Two-Out target a_lto = (sum_G - x_i - x_j) / (|G| - 2), strictly independent of x_i and x_j.
    Unmixed trials (or groups of size 2) fall back to x_i and the standard Leave-One-Out target.
    """
    dev = Xtr.device
    g = bank.trial_group[b]
    counts = bank.counts[g]
    members = bank.members[g]
    B, M = members.shape

    valid_m = members >= 0
    Xm = Xtr[members.clamp(min=0)]
    g_sum = (Xm * valid_m[:, :, None, None]).sum(dim=1)

    xi = Xtr[b]
    loo = (g_sum - xi) / (counts - 1).clamp(min=1)[:, None, None]
    valid_target = counts >= 2

    is_self = members == b[:, None]
    cand_mask = valid_m & (~is_self)
    rand_keys = torch.rand(B, M, generator=gen).to(dev).masked_fill(~cand_mask, -1.0)
    j_pos = rand_keys.argmax(dim=1)
    j_idx = members[torch.arange(B, device=dev), j_pos].clamp(min=0)
    xj = Xtr[j_idx]

    do_mix = (torch.rand(B, generator=gen).to(dev) < p_mix) & (counts >= 3)
    theta = torch.rand(B, generator=gen).to(dev) * theta_max
    c = torch.cos(theta)[:, None, None]
    s = torch.sin(theta)[:, None, None]
    x_mixed = c * xi + s * xj
    lto = (g_sum - xi - xj) / (counts - 2).clamp(min=1)[:, None, None]

    x_out = torch.where(do_mix[:, None, None], x_mixed, xi)
    t_out = torch.where(do_mix[:, None, None], lto, loo)
    return x_out, t_out, valid_target


def _read_pace_ms() -> float:
    path = os.environ.get("AVED_PACE_FILE")
    if not path:
        return 0.0
    try:
        return float(Path(path).read_text().strip())
    except Exception:
        return 0.0


# ----------------------------------------------------------------------------------------------
# teacher
# ----------------------------------------------------------------------------------------------

def train_teacher(fold: Fold, ds: Dataset, norm, model_cfg: dict, train_cfg: dict, tcfg: dict,
                  device: torch.device, seed: int, log=print, init_state: dict | None = None) -> tuple[EEGNet, dict]:
    set_seed(seed + 1000)
    tr, va, te = fold.masks(ds)
    mean, std = norm
    X = torch.from_numpy((ds.X - mean[:, None]) / std[:, None]).to(device)
    y = torch.from_numpy(ds.y).to(device)
    banks = {name: GroupBank(ds.group[m], device) for name, m in (("tr", tr), ("va", va), ("te", te))}
    idx = {name: torch.as_tensor(np.flatnonzero(m), device=device) for name, m in (("tr", tr), ("va", va), ("te", te))}
    Xva, yva = fixed_averages(X[idx["va"]], y[idx["va"]], banks["va"], tcfg["val_k"], seed, draws=3)

    model = EEGNet(ds.X.shape[1], ds.X.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    gen = torch.Generator().manual_seed(seed + 1000)
    bs = train_cfg["batch_size"]
    best = {"val_loss": _eval(model, Xva, yva)[0] if init_state is not None else np.inf,
            "epoch": 0, "state": copy.deepcopy(model.state_dict())}   # epoch 0 = initialisation
    t0 = time.perf_counter()
    n_epochs = tcfg["max_epochs"] if tcfg.get("train", True) else 0                        # train: false -> random teacher
    for epoch in range(1, n_epochs + 1):
        model.train()
        pace_ms = _read_pace_ms()
        Xa, ya = zip(*[banks["tr"].sample_averages(X[idx["tr"]], y[idx["tr"]], tcfg["k_set"], gen)
                       for _ in range(tcfg["draws_per_epoch"])])
        Xa, ya = torch.cat(Xa), torch.cat(ya)
        perm = torch.randperm(len(ya), generator=gen).to(device)
        for step_i, i in enumerate(range(0, len(perm), bs)):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(Xa[b]), ya[b]).backward()
            opt.step()
            model.apply_max_norm()
            if pace_ms > 0.0 and step_i % 2 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                time.sleep(pace_ms / 1000.0)
        val_loss, val_acc = _eval(model, Xva, yva)
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if epoch % 25 == 0 or epoch == 1:
            log(f"  [teacher] epoch {epoch:3d} val_loss {val_loss:.4f} val_acc(avg{tcfg['val_k']}) {val_acc:.3f}")
        if epoch - best["epoch"] >= tcfg["patience"]:
            break
    model.load_state_dict(best["state"])
    model.eval()
    info = {"teacher_best_epoch": best["epoch"], "teacher_train_time_s": round(time.perf_counter() - t0, 1),
            "teacher_val_acc_avg": _eval(model, Xva, yva)[1]}
    for k in (1, 3, 6):    # teacher accuracy on test-session averages of k trials (k=1: single trials)
        Xt, yt = (X[idx["te"]], y[idx["te"]]) if k == 1 else fixed_averages(X[idx["te"]], y[idx["te"]], banks["te"], k, seed, 3)
        info[f"teacher_test_acc_avg{k}"] = _eval(model, Xt, yt)[1]
    log(f"  [teacher] best epoch {best['epoch']}, test acc single/avg3/avg6: "
        f"{info['teacher_test_acc_avg1']:.3f} / {info['teacher_test_acc_avg3']:.3f} / {info['teacher_test_acc_avg6']:.3f}")
    return model, info


@torch.no_grad()
def _eval(model, X, y, bs: int = 2048) -> tuple[float, float]:
    model.eval()
    logits = torch.cat([model(X[i:i + bs]) for i in range(0, len(y), bs)])
    return F.cross_entropy(logits, y).item(), float((logits.argmax(1) == y).float().mean())


# ----------------------------------------------------------------------------------------------
# student
# ----------------------------------------------------------------------------------------------

def lateral_operator(ch_names: list[str], device) -> torch.Tensor:
    P = torch.zeros(len(MIRROR_PAIRS), len(ch_names), device=device)
    for i, (a, b) in enumerate(MIRROR_PAIRS):
        P[i, ch_names.index(a)], P[i, ch_names.index(b)] = 1.0, -1.0
    return P


def train_red(fold: Fold, ds: Dataset, cfg: dict, variant: dict, device: torch.device, seed: int,
              teacher_cache: Path, log=print, init_state: dict | None = None) -> dict:
    """Train the teacher (or load it from ``teacher_cache``) and one student variant on one fold.

    ``init_state`` (an EEGNet state_dict, e.g. a cross-subject pretrained model) initialises the teacher and the
    student's EEGNet; the student's initialisation is epoch 0 of early stopping (the ERP decoder starts random)."""
    tr, va, te = fold.masks(ds)
    mean, std = channel_stats(ds.X[tr])
    model_cfg, train_cfg = cfg["model"], cfg["training"]

    avg_aug = variant.get("avg_aug", False)
    use_fpd = bool(variant.get("fpd", False))
    use_clean_red = bool(variant.get("clean_red", False))
    use_oof_kd = bool(variant.get("oof_kd", False))
    if avg_aug and (variant["n2n"] or variant["critic"] or variant["kd_naive"] or use_fpd or use_oof_kd):
        raise ValueError("avg_aug is a cross-entropy-only control")
    needs_teacher = variant["critic"] or variant["kd_naive"] or use_fpd
    teacher, tinfo = None, {}
    if needs_teacher or (cfg["teacher"].get("always_train", True) and not avg_aug and not use_oof_kd):
        if teacher_cache.exists():
            ck = torch.load(teacher_cache, map_location=device, weights_only=False)
            teacher = EEGNet(ds.X.shape[1], ds.X.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
            teacher.load_state_dict(ck["state_dict"])
            teacher.eval()
            tinfo = ck["info"]
            log(f"  [teacher] loaded {teacher_cache.name}")
        else:
            teacher, tinfo = train_teacher(fold, ds, (mean, std), model_cfg, train_cfg, cfg["teacher"], device, seed, log,
                                           init_state=init_state)
            teacher_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = teacher_cache.with_suffix(f".tmp{os.getpid()}")       # atomic write: parallel runs may share the cache
            torch.save({"state_dict": teacher.state_dict(), "info": tinfo, "channel_mean": mean, "channel_std": std,
                        "model_cfg": model_cfg, "dropout": train_cfg["dropout"], "fold": fold.name}, tmp)
            os.replace(tmp, teacher_cache)
        for p in teacher.parameters():
            p.requires_grad_(False)

    set_seed(seed)
    X = torch.from_numpy((ds.X - mean[:, None]) / std[:, None]).to(device)
    y = torch.from_numpy(ds.y).to(device)
    itr, iva, ite = (torch.as_tensor(np.flatnonzero(m), device=device) for m in (tr, va, te))
    Xtr, ytr = X[itr], y[itr]
    bank = GroupBank(ds.group[tr], device)
    if variant["target"] == "group_loo":
        target, valid = bank.loo_targets(Xtr)
    elif variant["target"] == "class_mean":
        target, valid = _class_mean_targets(Xtr, ytr, ds.subject[tr]), torch.ones(len(ytr), dtype=torch.bool, device=device)
    elif variant["target"] == "group_loo_aligned":   # latency-aligned leave-one-out targets (aved/alignment.py)
        from .alignment import aligned_loo_targets
        tgt, vld, mean_shift = aligned_loo_targets(Xtr.cpu().numpy(), ds.group[tr], variant.get("align_max_shift", 3),
                                                   variant.get("align_iters", 3))
        target, valid = torch.from_numpy(tgt).to(device), torch.from_numpy(vld).to(device)
        log(f"  aligned targets: mean |shift| {mean_shift:.2f} samples")
    elif variant["target"] == "self":       # autoencoder / non-averaged control: input trial itself
        target, valid = Xtr, torch.ones(len(ytr), dtype=torch.bool, device=device)
    else:
        raise ValueError(variant["target"])
    P = lateral_operator(ds.ch_names, device)

    oof_logits = None
    if use_oof_kd:
        oof_logits = _compute_oof_teacher_logits(Xtr, ytr, ds.group[tr], ds.session[tr], target, model_cfg, train_cfg,
                                                 cfg["teacher"], device, seed)

    student = REDStudent(ds.X.shape[1], ds.X.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
    fpd_proj = nn.ModuleDict().to(device)
    h1_t_norm = f2_t_norm = f2_mu = f2_sd = target_chan_std = None
    if use_clean_red:
        is_avg_teacher = any(k > 1 for k in cfg["teacher"]["k_set"])
        target_chan_std = (target[valid].std(dim=(0, 2), keepdim=True).clamp(min=1e-4)
                           if is_avg_teacher else torch.ones((1, ds.X.shape[1], 1), device=device))
    if use_fpd:
        with torch.no_grad():
            h1_t, f2_t, _ = teacher.encode_deterministic(target)
            h1_mu = h1_t[valid].mean(dim=(0, 2, 3), keepdim=True)
            h1_sd = h1_t[valid].std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
            f2_mu = f2_t[valid].mean(dim=0, keepdim=True)
            f2_sd = f2_t[valid].std(dim=0, keepdim=True).clamp(min=1e-4)
            h1_t_norm = (h1_t - h1_mu) / h1_sd
            f2_t_norm = (f2_t - f2_mu) / f2_sd
        fpd_proj["p1"] = nn.Conv2d(h1_t.shape[1], h1_t.shape[1], 1).to(device)
        fpd_proj["p2"] = nn.Linear(f2_t.shape[1], f2_t.shape[1]).to(device)

    opt = torch.optim.Adam(list(student.parameters()) + list(fpd_proj.parameters()), lr=train_cfg["lr"])
    gen = torch.Generator().manual_seed(seed)
    bs, tau, lam = train_cfg["batch_size"], cfg["loss"]["tau"], cfg["loss"]
    best = {"val_loss": np.inf, "epoch": -1, "state": None}
    if init_state is not None:
        student.eegnet.load_state_dict(init_state)
        val_loss, val_acc = _eval(student.eegnet, X[iva], y[iva])
        tinfo = {**tinfo, "init_val_acc": val_acc, "init_test_acc": _eval(student.eegnet, X[ite], y[ite])[1]}
        best = {"val_loss": val_loss, "epoch": 0, "state": copy.deepcopy(student.state_dict())}
    use_ivrm = bool(variant.get("ivrm", False))
    ivrm_p = float(variant.get("ivrm_p", 0.5))
    ivrm_theta_max = float(variant.get("ivrm_theta_max", math.pi / 4))
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        student.train()
        fpd_proj.train()
        pace_ms = _read_pace_ms()
        Xep, yep = Xtr, ytr
        if avg_aug:     # single trials + one fresh set of random k-trial averages per epoch (about 50/50)
            Xa, ya = zip(*[bank.sample_averages(Xtr, ytr, variant["avg_aug_k"], gen)
                           for _ in range(variant["avg_aug_draws"])])
            Xep, yep = torch.cat([Xtr, *Xa]), torch.cat([ytr, *ya])
        perm = torch.randperm(len(yep), generator=gen).to(device)
        sums_t = {k: torch.zeros((), device=device) for k in ("ce", "n2n", "critic", "kd")}
        for step_i, i in enumerate(range(0, len(perm), bs)):
            if step_i > 0 and step_i % 16 == 0:
                pace_ms = _read_pace_ms()
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            if use_ivrm:
                xb, tb, vb = sample_ivrm_batch(Xtr, bank, b, gen, p_mix=ivrm_p, theta_max=ivrm_theta_max)
            else:
                xb, tb, vb = Xep[b], target[b], valid[b]
            if use_clean_red or use_fpd:
                _, h1_c, f2_c, feat = student.eegnet.encode_with_clean(xb)
                logits = student.eegnet.classifier(feat)
                recon = student.decoder(h1_c) if (variant["n2n"] or variant["critic"]) else None
            else:
                logits, recon = student(xb)
            loss = F.cross_entropy(logits, yep[b])
            sums_t["ce"] += loss.detach() * len(b)
            if variant["n2n"]:
                if vb.any():
                    r, t = recon[vb], tb[vb]
                    l_rec = F.mse_loss(r, t) + lam["beta_lateral"] * F.mse_loss(P @ r, P @ t)
                    loss = loss + lam["lambda_n2n"] * l_rec
                    sums_t["n2n"] += l_rec.detach() * len(b)
            if variant["critic"]:
                rec_in = recon
                if use_clean_red:
                    rec_sd = recon.detach().std(dim=(0, 2), keepdim=True).clamp(min=1e-4)
                    rec_in = recon * (target_chan_std / rec_sd)
                t_logits = teacher(rec_in)
                l_crit = F.cross_entropy(t_logits, ytr[b]) + tau ** 2 * _kd(logits, t_logits.detach(), tau)
                loss = loss + lam["lambda_critic"] * l_crit
                sums_t["critic"] += l_crit.detach() * len(b)
            if variant["kd_naive"]:
                if vb.any():
                    with torch.no_grad():
                        t_logits = teacher(tb[vb])
                    l_kd = tau ** 2 * _kd(logits[vb], t_logits, tau)
                    loss = loss + lam["lambda_kd"] * l_kd
                    sums_t["kd"] += l_kd.detach() * len(b)
            if use_oof_kd and vb.any():
                l_kd = tau ** 2 * _kd(logits[vb], oof_logits[b][vb], tau)
                loss = 0.5 * loss + 0.5 * l_kd
                sums_t["kd"] += l_kd.detach() * len(b)
            if use_fpd and vb.any():
                p1_out = fpd_proj["p1"](h1_c[vb])
                p2_out = fpd_proj["p2"](f2_c[vb])
                l_f = F.mse_loss(p1_out, h1_t_norm[b][vb]) + F.mse_loss(p2_out, f2_t_norm[b][vb])
                p2_raw = p2_out * f2_sd + f2_mu
                t_lo_proj = teacher.classifier(p2_raw)
                l_crit_f = F.cross_entropy(t_lo_proj, ytr[b][vb]) + tau ** 2 * _kd(logits[vb], t_lo_proj.detach(), tau)
                loss = loss + 0.5 * l_f + lam["lambda_critic"] * l_crit_f
                sums_t["n2n"] += l_f.detach() * len(b)
                sums_t["critic"] += l_crit_f.detach() * len(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            student.apply_max_norm()
            if pace_ms > 0.0 and step_i % 2 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                time.sleep(pace_ms / 1000.0)
        sums = {k: float(v.item()) for k, v in sums_t.items()}
        val_loss, val_acc = _eval(student.eegnet, X[iva], y[iva])
        history.append({"epoch": epoch, **{f"train_{k}": v / len(yep) for k, v in sums.items()},
                        "val_loss": val_loss, "val_acc": val_acc})
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in student.state_dict().items()}}
        if epoch % 25 == 0 or epoch == 1:
            log(f"  epoch {epoch:3d} ce {history[-1]['train_ce']:.4f} n2n {history[-1]['train_n2n']:.4f} "
                f"critic {history[-1]['train_critic']:.4f} kd {history[-1]['train_kd']:.4f} "
                f"val_loss {val_loss:.4f} val_acc {val_acc:.3f}")
        if epoch - best["epoch"] >= train_cfg["patience"]:
            log(f"  early stop at epoch {epoch} (best {best['epoch']})")
            break
    train_time = time.perf_counter() - t0
    student.load_state_dict(best["state"])
    student.eval()

    with torch.no_grad():
        logits = torch.cat([student(X[ite][i:i + 2048])[0] for i in range(0, len(ite), 2048)])
        prob = torch.softmax(logits, 1)[:, 1].cpu().numpy()
        rec_info = (_reconstruction_quality(student, X[ite], ds.group[te], P, device, use_clean=use_clean_red)
                    if (variant["n2n"] or variant["critic"]) else {})
    info = {"best_epoch": best["epoch"], "epochs_run": len(history), "val_acc": _eval(student.eegnet, X[iva], y[iva])[1],
            "train_time_s": round(train_time, 1), "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "n_test": int(te.sum()), **tinfo, **rec_info}
    return {
        "test_mask": te, "score": prob, "pred": (prob > 0.5).astype(np.int64), "info": info, "history": history,
        "checkpoint": {"state_dict": student.state_dict(), "channel_mean": mean, "channel_std": std,
                       "model_cfg": model_cfg, "train_cfg": train_cfg, "variant": variant, "n_channels": ds.X.shape[1],
                       "n_times": ds.X.shape[2], "fold": fold.name, "student": True},
    }


def _compute_oof_teacher_logits(Xtr, ytr, grp_tr, sess_tr, loo_tr, model_cfg, train_cfg, tcfg, device, seed) -> torch.Tensor:
    """Cross-fitted out-of-fold averaged-teacher logits across training sessions (eliminates in-sample overfitting)."""
    oof = torch.zeros(len(ytr), 2, device=device)
    sessions = np.unique(sess_tr)
    k_set = tcfg["k_set"]
    val_k = tcfg["val_k"]
    for vs in sessions:
        m_in = sess_tr != vs
        m_out = sess_tr == vs
        if not m_in.any():
            continue
        set_seed(seed + 2000 + int(vs))
        gen = torch.Generator().manual_seed(seed + 2000 + int(vs))
        bank_in = GroupBank(grp_tr[m_in], device)
        bank_out = GroupBank(grp_tr[m_out], device)
        Xin, yin = Xtr[m_in], ytr[m_in]
        Xva, yva = (Xtr[m_out], ytr[m_out]) if val_k == 1 else fixed_averages(Xtr[m_out], ytr[m_out], bank_out, val_k, seed, draws=3)
        net = EEGNet(Xtr.shape[1], Xtr.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=train_cfg["lr"])
        best = {"vl": np.inf, "ep": 0, "st": copy.deepcopy(net.state_dict())}
        for ep in range(1, tcfg["max_epochs"] + 1):
            net.train()
            Xa, ya = zip(*[bank_in.sample_averages(Xin, yin, k_set, gen) for _ in range(tcfg["draws_per_epoch"])])
            Xa, ya = torch.cat(Xa), torch.cat(ya)
            perm = torch.randperm(len(ya), generator=gen).to(device)
            for i in range(0, len(perm), train_cfg["batch_size"]):
                b = perm[i:i + train_cfg["batch_size"]]
                if len(b) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(Xa[b]), ya[b]).backward()
                opt.step()
                net.apply_max_norm()
            vl, _ = _eval(net, Xva, yva)
            if vl < best["vl"]:
                best = {"vl": vl, "ep": ep, "st": copy.deepcopy(net.state_dict())}
            if ep - best["ep"] >= tcfg["patience"]:
                break
        net.load_state_dict(best["st"])
        net.eval()
        with torch.no_grad():
            oof[m_out] = net(loo_tr[m_out])
    return oof


def _kd(student_logits, teacher_logits, tau):
    return F.kl_div(F.log_softmax(student_logits / tau, 1), F.softmax(teacher_logits / tau, 1), reduction="batchmean")


def _class_mean_targets(X, y, subject) -> torch.Tensor:
    """Context-marginalised target: the subject's class-mean ERP over all training trials."""
    out = torch.empty_like(X)
    subject = torch.as_tensor(subject, device=X.device)
    for s in subject.unique():
        for k in (0, 1):
            m = (subject == s) & (y == k)
            out[m] = X[m].mean(0)
    return out


@torch.no_grad()
def _reconstruction_quality(student, Xte, group_te, P, device, use_clean: bool = False) -> dict:
    """How well single-trial reconstructions match the leave-one-out average of the test trial's group.

    R^2 = 1 - MSE(recon, a) / MSE(0, a) on all channels and on the left-right difference signals;
    the a's noise is independent of the input, so this measures recovery of the group ERP from one trial.
    """
    bank = GroupBank(group_te, device)
    a, valid = bank.loo_targets(Xte)
    if use_clean:
        recon = torch.cat([student.decoder(student.eegnet.encode_with_clean(Xte[i:i + 2048])[1])
                           for i in range(0, len(Xte), 2048)])[valid]
    else:
        recon = torch.cat([student(Xte[i:i + 2048])[1] for i in range(0, len(Xte), 2048)])[valid]
    a = a[valid]
    r2 = 1 - F.mse_loss(recon, a).item() / a.pow(2).mean().item()
    r2_lat = 1 - F.mse_loss(P @ recon, P @ a).item() / (P @ a).pow(2).mean().item()
    return {"recon_r2_test": round(r2, 4), "recon_r2_lateral_test": round(r2_lat, 4)}


# ----------------------------------------------------------------------------------------------
# Full-calibration Cross-Validated Calibration Distillation (CVCD) into a single EEGNet
# ----------------------------------------------------------------------------------------------

def _train_internal_eegnet(Xtr, ytr, Xva, yva, model_cfg, train_cfg, device, seed) -> tuple[EEGNet, int]:
    set_seed(seed)
    model = EEGNet(Xtr.shape[1], Xtr.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    gen = torch.Generator().manual_seed(seed)
    bs = train_cfg["batch_size"]
    best = {"val_loss": np.inf, "epoch": 1, "state": copy.deepcopy(model.state_dict())}
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        model.train()
        pace_ms = _read_pace_ms()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        for step_i, i in enumerate(range(0, len(perm), bs)):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(Xtr[b]), ytr[b]).backward()
            opt.step()
            model.apply_max_norm()
            if pace_ms > 0.0 and step_i % 2 == 0:
                time.sleep(pace_ms / 1000.0)
        vl, _ = _eval(model, Xva, yva)
        if vl < best["val_loss"]:
            best = {"val_loss": vl, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        if epoch - best["epoch"] >= train_cfg["patience"]:
            break
    model.load_state_dict(best["state"])
    model.eval()
    return model, best["epoch"]


def _train_internal_fpd(Xtr, ytr, grp_tr, Xva, yva, model_cfg, train_cfg, lam, device, seed,
                        teacher: EEGNet) -> tuple[EEGNet, int]:
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    set_seed(seed)
    bank = GroupBank(grp_tr, device)
    target_loo, valid_loo = bank.loo_targets(Xtr)
    with torch.no_grad():
        h1_t, f2_t, _ = teacher.encode_deterministic(target_loo)
        h1_mu = h1_t[valid_loo].mean(dim=(0, 2, 3), keepdim=True)
        h1_sd = h1_t[valid_loo].std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
        f2_mu = f2_t[valid_loo].mean(dim=0, keepdim=True)
        f2_sd = f2_t[valid_loo].std(dim=0, keepdim=True).clamp(min=1e-4)
        h1_t_norm = (h1_t - h1_mu) / h1_sd
        f2_t_norm = (f2_t - f2_mu) / f2_sd

    net = EEGNet(Xtr.shape[1], Xtr.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
    proj = nn.ModuleDict({
        "p1": nn.Conv2d(h1_t.shape[1], h1_t.shape[1], 1),
        "p2": nn.Linear(f2_t.shape[1], f2_t.shape[1]),
    }).to(device)
    opt = torch.optim.Adam(list(net.parameters()) + list(proj.parameters()), lr=train_cfg["lr"])
    gen = torch.Generator().manual_seed(seed)
    bs, tau = train_cfg["batch_size"], lam["tau"]
    best = {"val_loss": np.inf, "epoch": 1, "state": copy.deepcopy(net.state_dict())}
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        net.train()
        proj.train()
        pace_ms = _read_pace_ms()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        for step_i, i in enumerate(range(0, len(perm), bs)):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            _, h1_c, f2_c, feat = net.encode_with_clean(Xtr[b])
            lo = net.classifier(feat)
            loss = F.cross_entropy(lo, ytr[b])
            vb = valid_loo[b]
            if vb.any():
                p1_o = proj["p1"](h1_c[vb])
                p2_o = proj["p2"](f2_c[vb])
                l_f = F.mse_loss(p1_o, h1_t_norm[b][vb]) + F.mse_loss(p2_o, f2_t_norm[b][vb])
                t_lo = teacher.classifier(p2_o * f2_sd + f2_mu)
                l_cr = F.cross_entropy(t_lo, ytr[b][vb]) + (tau ** 2) * _kd(lo[vb], t_lo.detach(), tau)
                loss = loss + 0.5 * l_f + lam["lambda_critic"] * l_cr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            net.apply_max_norm()
            if pace_ms > 0.0 and step_i % 4 == 0:
                time.sleep(pace_ms / 1000.0)
        vl, _ = _eval(net, Xva, yva)
        if vl < best["val_loss"]:
            best = {"val_loss": vl, "epoch": epoch, "state": copy.deepcopy(net.state_dict())}
        if epoch - best["epoch"] >= train_cfg["patience"]:
            break
    net.load_state_dict(best["state"])
    net.eval()
    return net, best["epoch"]


def _train_internal_red(Xtr, ytr, grp_tr, Xva, yva, ch_names, model_cfg, train_cfg, lam, device, seed,
                        teacher: EEGNet, use_ivrm: bool = False, ivrm_p: float = 0.5,
                        ivrm_theta_max: float = math.pi / 4) -> tuple[EEGNet, int]:
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    set_seed(seed)
    bank = GroupBank(grp_tr, device)
    target_loo, valid_loo = bank.loo_targets(Xtr)
    P = lateral_operator(ch_names, device)

    student = REDStudent(Xtr.shape[1], Xtr.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
    opt = torch.optim.Adam(student.parameters(), lr=train_cfg["lr"])
    gen = torch.Generator().manual_seed(seed)
    bs, tau = train_cfg["batch_size"], lam["tau"]
    best = {"val_loss": np.inf, "epoch": 1, "state": copy.deepcopy(student.eegnet.state_dict())}
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        student.train()
        pace_ms = _read_pace_ms()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        for step_i, i in enumerate(range(0, len(perm), bs)):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            if use_ivrm:
                xb, tb, vb = sample_ivrm_batch(Xtr, bank, b, gen, p_mix=ivrm_p, theta_max=ivrm_theta_max)
            else:
                xb, tb, vb = Xtr[b], target_loo[b], valid_loo[b]
            logits, recon = student(xb)
            loss = F.cross_entropy(logits, ytr[b])
            if vb.any():
                r, t = recon[vb], tb[vb]
                l_rec = F.mse_loss(r, t) + lam["beta_lateral"] * F.mse_loss(P @ r, P @ t)
                loss = loss + lam["lambda_n2n"] * l_rec
            t_logits = teacher(recon)
            l_crit = F.cross_entropy(t_logits, ytr[b]) + (tau ** 2) * _kd(logits, t_logits.detach(), tau)
            loss = loss + lam["lambda_critic"] * l_crit
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            student.apply_max_norm()
            if pace_ms > 0.0 and step_i % 2 == 0:
                time.sleep(pace_ms / 1000.0)
        vl, _ = _eval(student.eegnet, Xva, yva)
        if vl < best["val_loss"]:
            best = {"val_loss": vl, "epoch": epoch, "state": copy.deepcopy(student.eegnet.state_dict())}
        if epoch - best["epoch"] >= train_cfg["patience"]:
            break
    out_net = EEGNet(Xtr.shape[1], Xtr.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
    out_net.load_state_dict(best["state"])
    out_net.eval()
    return out_net, best["epoch"]


def train_red_cvcd(fold: Fold, ds: Dataset, cfg: dict, variant: dict, device: torch.device, seed: int,
                   teacher_cache: Path, log=print) -> dict:
    """Full-calibration Cross-Validated Calibration Distillation (CVCD) into a single EEGNet.

    Uses all non-test calibration sessions of ``fold.test_subjects[0]`` (strictly zero test-session leakage):
      1. Internal K-fold cross-validation across the K calibration sessions (K = 5 in standard within-subject
         leave-one-session-out), early-stopping each internal fold on its held-out calibration session.
      2. Distilling the K internal models (+ full-calibration Noise2Noise reconstruction & ensemble critic when
         RED is enabled) into ONE single deployment EEGNet trained on all K calibration sessions.
    """
    if fold.protocol != "within":
        raise ValueError("train_red_cvcd applies to the within protocol only")
    t0 = time.perf_counter()
    subj = fold.test_subjects[0]
    te_sess = fold.test_session
    cal_sessions = sorted(set(fold.train_sessions) | ({fold.val_session} if fold.val_session is not None else set()))
    assert te_sess not in cal_sessions

    m_cal = (ds.subject == subj) & np.isin(ds.session, cal_sessions)
    m_te = (ds.subject == subj) & (ds.session == te_sess)

    mean, std = channel_stats(ds.X[m_cal])
    X_cal = torch.from_numpy((ds.X[m_cal] - mean[:, None]) / std[:, None]).to(device)
    y_cal = torch.from_numpy(ds.y[m_cal]).to(device)
    sess_cal = ds.session[m_cal]
    grp_cal = ds.group[m_cal]
    X_te = torch.from_numpy((ds.X[m_te] - mean[:, None]) / std[:, None]).to(device)

    model_cfg, train_cfg, lam = cfg["model"], cfg["training"], cfg["loss"]
    use_red = bool(variant.get("n2n", False) or variant.get("critic", False))
    use_fpd = bool(variant.get("fpd", False))
    use_ivrm = bool(variant.get("ivrm", False))
    ivrm_p = float(variant.get("ivrm_p", 0.5))
    ivrm_theta_max = float(variant.get("ivrm_theta_max", math.pi / 4))

    tcache_dir = teacher_cache.parent / "cvcd_internal"
    tcache_dir.mkdir(parents=True, exist_ok=True)

    internal_models, best_epochs, oof_accs = [], [], []
    oof_cal_logits = torch.zeros(len(y_cal), 2, device=device)
    for j, val_s in enumerate(cal_sessions):
        iva = np.flatnonzero(sess_cal == val_s)
        itr = np.flatnonzero(sess_cal != val_s)
        t_file = tcache_dir / f"{fold.name}_in{val_s}.pt"
        if t_file.exists():
            ck = torch.load(t_file, map_location=device, weights_only=False)
            base_mj = EEGNet(X_cal.shape[1], X_cal.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
            base_mj.load_state_dict(ck["state_dict"])
            base_mj.eval()
            base_ep = int(ck["epoch"])
        else:
            base_mj, base_ep = _train_internal_eegnet(
                X_cal[itr], y_cal[itr], X_cal[iva], y_cal[iva], model_cfg, train_cfg, device, seed * 10 + j
            )
            tmp = t_file.with_suffix(f".tmp{os.getpid()}")
            torch.save({"state_dict": base_mj.state_dict(), "epoch": base_ep}, tmp)
            os.replace(tmp, t_file)

        if use_fpd:
            mj, epj = _train_internal_fpd(
                X_cal[itr], y_cal[itr], grp_cal[itr], X_cal[iva], y_cal[iva],
                model_cfg, train_cfg, lam, device, seed * 10 + j, teacher=base_mj,
            )
        elif not use_red:
            mj, epj = base_mj, base_ep
        else:
            mj, epj = _train_internal_red(
                X_cal[itr], y_cal[itr], grp_cal[itr], X_cal[iva], y_cal[iva], ds.ch_names,
                model_cfg, train_cfg, lam, device, seed * 10 + j, teacher=base_mj,
                use_ivrm=use_ivrm, ivrm_p=ivrm_p, ivrm_theta_max=ivrm_theta_max,
            )
        internal_models.append(mj)
        best_epochs.append(epj)
        with torch.no_grad():
            lo_va = mj(X_cal[iva])
            oof_cal_logits[iva] = lo_va
            oof_accs.append(float((lo_va.argmax(1) == y_cal[iva]).float().mean()))

    val_cv_acc = float(np.mean(oof_accs))
    with torch.no_grad():
        ens_prob = (sum(torch.softmax(m(X_te), 1)[:, 1] for m in internal_models) / len(internal_models)).cpu().numpy()
        ens_test_acc = float(((ens_prob > 0.5) == ds.y[m_te]).mean())
        ens_cal_logits = sum(m(X_cal) for m in internal_models) / len(internal_models)

    target_epochs = max(1, min(train_cfg["max_epochs"], int(round(float(np.median(best_epochs)) * 1.15))))
    if train_cfg["max_epochs"] >= 30:
        target_epochs = max(30, target_epochs)
    set_seed(seed + 777)
    bs, tau = train_cfg["batch_size"], lam["tau"]
    gen = torch.Generator().manual_seed(seed + 777)
    P = lateral_operator(ds.ch_names, device)

    if use_fpd:
        bank_all = GroupBank(grp_cal, device)
        target_all, valid_all = bank_all.loo_targets(X_cal)
        # Train a clean full-calibration single-trial teacher or use internal models' LOO logits + top internal teacher features
        ref_teacher = internal_models[int(np.argmax(oof_accs))]
        with torch.no_grad():
            h1_t, f2_t, _ = ref_teacher.encode_deterministic(target_all)
            h1_mu = h1_t[valid_all].mean(dim=(0, 2, 3), keepdim=True)
            h1_sd = h1_t[valid_all].std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
            f2_mu = f2_t[valid_all].mean(dim=0, keepdim=True)
            f2_sd = f2_t[valid_all].std(dim=0, keepdim=True).clamp(min=1e-4)
            h1_t_norm = (h1_t - h1_mu) / h1_sd
            f2_t_norm = (f2_t - f2_mu) / f2_sd
            ens_loo_logits = sum(m(target_all) for m in internal_models) / len(internal_models)
            blend_cal_logits = 0.5 * oof_cal_logits + 0.5 * ens_cal_logits

        final_net = EEGNet(X_cal.shape[1], X_cal.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
        proj = nn.ModuleDict({
            "p1": nn.Conv2d(h1_t.shape[1], h1_t.shape[1], 1),
            "p2": nn.Linear(f2_t.shape[1], f2_t.shape[1]),
        }).to(device)
        opt = torch.optim.Adam(list(final_net.parameters()) + list(proj.parameters()), lr=train_cfg["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=target_epochs, eta_min=train_cfg["lr"] * 0.1)
        for epoch in range(1, target_epochs + 1):
            final_net.train()
            proj.train()
            pace_ms = _read_pace_ms()
            perm = torch.randperm(len(y_cal), generator=gen).to(device)
            for step_i, i in enumerate(range(0, len(perm), bs)):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                _, h1_c, f2_c, feat = final_net.encode_with_clean(X_cal[b])
                lo = final_net.classifier(feat)
                loss = 0.5 * F.cross_entropy(lo, y_cal[b]) + 0.5 * (tau ** 2) * _kd(lo, blend_cal_logits[b], tau)
                vb = valid_all[b]
                if vb.any():
                    p1_o = proj["p1"](h1_c[vb])
                    p2_o = proj["p2"](f2_c[vb])
                    l_f = F.mse_loss(p1_o, h1_t_norm[b][vb]) + F.mse_loss(p2_o, f2_t_norm[b][vb])
                    t_lo = ref_teacher.classifier(p2_o * f2_sd + f2_mu)
                    l_cr = F.cross_entropy(t_lo, y_cal[b][vb]) + 0.5 * (tau ** 2) * _kd(lo[vb], ens_loo_logits[b][vb], tau)
                    loss = loss + 0.4 * l_f + 0.4 * l_cr
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                final_net.apply_max_norm()
                if pace_ms > 0.0 and step_i % 4 == 0:
                    time.sleep(pace_ms / 1000.0)
            sched.step()
        deployed = final_net.eval()
        rec_info = {}
        ckpt_state = deployed.state_dict()
        is_student = False
    elif not use_red:
        final_net = EEGNet(X_cal.shape[1], X_cal.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
        opt = torch.optim.Adam(final_net.parameters(), lr=train_cfg["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=target_epochs, eta_min=train_cfg["lr"] * 0.1)
        for epoch in range(1, target_epochs + 1):
            final_net.train()
            pace_ms = _read_pace_ms()
            perm = torch.randperm(len(y_cal), generator=gen).to(device)
            for step_i, i in enumerate(range(0, len(perm), bs)):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                lo = final_net(X_cal[b])
                loss = 0.5 * F.cross_entropy(lo, y_cal[b]) + 0.5 * (tau ** 2) * _kd(lo, ens_cal_logits[b], tau)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                final_net.apply_max_norm()
                if pace_ms > 0.0 and step_i % 2 == 0:
                    time.sleep(pace_ms / 1000.0)
            sched.step()
        deployed = final_net.eval()
        rec_info = {}
        ckpt_state = deployed.state_dict()
        is_student = False
    else:
        bank_all = GroupBank(grp_cal, device)
        target_all, valid_all = bank_all.loo_targets(X_cal)
        student = REDStudent(X_cal.shape[1], X_cal.shape[2], dropout=train_cfg["dropout"], **model_cfg).to(device)
        opt = torch.optim.Adam(student.parameters(), lr=train_cfg["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=target_epochs, eta_min=train_cfg["lr"] * 0.1)
        for epoch in range(1, target_epochs + 1):
            student.train()
            pace_ms = _read_pace_ms()
            perm = torch.randperm(len(y_cal), generator=gen).to(device)
            for step_i, i in enumerate(range(0, len(perm), bs)):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                if use_ivrm:
                    xb, tb, vb = sample_ivrm_batch(X_cal, bank_all, b, gen, p_mix=ivrm_p, theta_max=ivrm_theta_max)
                else:
                    xb, tb, vb = X_cal[b], target_all[b], valid_all[b]
                logits, recon = student(xb)
                loss = 0.5 * F.cross_entropy(logits, y_cal[b]) + 0.5 * (tau ** 2) * _kd(logits, ens_cal_logits[b], tau)
                if vb.any():
                    r, t = recon[vb], tb[vb]
                    l_rec = F.mse_loss(r, t) + lam["beta_lateral"] * F.mse_loss(P @ r, P @ t)
                    loss = loss + lam["lambda_n2n"] * l_rec
                t_rec_logits = sum(m(recon) for m in internal_models) / len(internal_models)
                l_crit = F.cross_entropy(t_rec_logits, y_cal[b]) + (tau ** 2) * _kd(logits, t_rec_logits.detach(), tau)
                loss = loss + lam["lambda_critic"] * l_crit
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                student.apply_max_norm()
                if pace_ms > 0.0 and step_i % 2 == 0:
                    time.sleep(pace_ms / 1000.0)
            sched.step()
        student.eval()
        deployed = student.eegnet
        rec_info = _reconstruction_quality(student, X_te, ds.group[m_te], P, device)
        ckpt_state = student.state_dict()
        is_student = True

    train_time = time.perf_counter() - t0
    with torch.no_grad():
        logits = torch.cat([deployed(X_te[i:i + 2048]) for i in range(0, len(X_te), 2048)])
        prob = torch.softmax(logits, 1)[:, 1].cpu().numpy()
    log(f"  [cvcd] cv_val {val_cv_acc:.3f}, ens{len(cal_sessions)} {ens_test_acc:.3f}, "
        f"single_distill {float(((prob > 0.5) == ds.y[m_te]).mean()):.3f} (epochs={target_epochs}, {train_time:.1f}s)")
    info = {"best_epoch": target_epochs, "epochs_run": target_epochs, "val_acc": val_cv_acc,
            "ens_test_acc": ens_test_acc, "train_time_s": round(train_time, 1),
            "n_train": int(m_cal.sum()), "n_val": 0, "n_test": int(m_te.sum()), **rec_info}
    return {
        "test_mask": m_te, "score": prob, "pred": (prob > 0.5).astype(np.int64), "info": info, "history": None,
        "checkpoint": {"state_dict": ckpt_state, "channel_mean": mean, "channel_std": std,
                       "model_cfg": model_cfg, "train_cfg": train_cfg, "variant": variant, "n_channels": ds.X.shape[1],
                       "n_times": ds.X.shape[2], "fold": fold.name, "student": is_student},
    }
