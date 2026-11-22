"""Train and evaluate a baseline or a Chapter 1 (RED) variant on one evaluation protocol, saving models and results.

Usage examples:
    python scripts/run_baseline.py --method eegnet --protocol within --device cuda
    python scripts/run_baseline.py --method dcpm   --protocol loso
    python scripts/run_baseline.py --method eegnet --protocol within --subjects 1 2 --sessions 1 --max-epochs 5   # smoke test

Methods:   eegnet | dcpm (with context templates, as in the paper) | dcpm_plain (without)
           red | red_n2n | red_critic | red_classmean | kd_naive   (Chapter 1, see configs/red.yaml)
Protocols: within | pooled | loso   (see aved/data.py)

Outputs (finished folds are skipped on re-run, so an interrupted run can simply be restarted):
    results/<method>/<protocol>/seed<seed>/
        run_info.json          configuration, preprocessing fingerprint, git commit, environment
        folds/<fold>.json      per-fold info and accuracy per test subject
        predictions/<fold>.csv per-trial labels, predictions and scores
        history/<fold>.csv     EEGNet training curves
        subject_results.csv    accuracy per test subject (and test session), rebuilt after every fold
    checkpoints/<method>/<protocol>/seed<seed>/<fold>.pt   trained model (torch.save; DCPM is pickled)
    checkpoints/teacher/<protocol>/seed<seed>/<config hash>/<fold>.pt   Chapter 1 teacher, shared by all RED variants
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from aved.config import load_config  # noqa: E402
from aved.data import (PROTOCOLS, SESSIONS, SUBJECTS, fold_subjects, limit_train_sessions, load_dataset,  # noqa: E402
                       make_folds)
from aved.train import resolve_device, train_dcpm, train_eegnet, limit_gpu_memory, VRAM_HELP  # noqa: E402
from aved.train_red import train_red, train_red_cvcd  # noqa: E402
from pretrain_subjects import pretrain_path  # noqa: E402

RED_METHODS = tuple(yaml.safe_load((ROOT / "configs/red.yaml").read_text())["variants"])
METHODS = ("eegnet", "dcpm", "dcpm_plain") + RED_METHODS


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "--", "aved", "scripts", "configs"], cwd=ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


NEW_KEYS_ALLOWED = {"teacher.train"}      # optional keys that are absent from the default config


def apply_overrides(cfg: dict, items: list[str]) -> None:
    """Apply KEY=VALUE overrides (dotted keys, YAML values). Unknown keys are an error (typos would otherwise
    silently run the default configuration)."""
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            sys.exit(f"bad --set item {item!r}: expected KEY=VALUE")
        *parents, leaf = key.split(".")
        node = cfg
        for k in parents:
            if not isinstance(node.get(k), dict):
                sys.exit(f"--set {key}: unknown section {k!r} (available: {sorted(node)})")
            node = node[k]
        if leaf not in node and key not in NEW_KEYS_ALLOWED:
            sys.exit(f"--set {key}: unknown key {leaf!r} (available: {sorted(node)})")
        node[leaf] = yaml.safe_load(raw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--protocol", choices=PROTOCOLS, required=True)
    ap.add_argument("--subjects", type=int, nargs="*", default=list(SUBJECTS),
                    help="test subjects to run (within, loso)")
    ap.add_argument("--sessions", type=int, nargs="*", default=list(SESSIONS),
                    help="test sessions to run (within, pooled)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0 ... (EEGNet only)")
    ap.add_argument("--max-vram-gb", type=float, help=VRAM_HELP)
    ap.add_argument("--max-epochs", type=int, help="override max_epochs (smoke tests)")
    ap.add_argument("--preprocess-config", default="configs/preprocess.yaml")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--overwrite", action="store_true", help="re-run folds that already have results")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. loss.lambda_critic=1.0 teacher.k_set=[1,2,3,4,5,6] "
                         "(values parsed as YAML); requires --tag")
    ap.add_argument("--tag", help="name suffix for this configuration: results go to results/<method>@<tag>/")
    ap.add_argument("--init", choices=("none", "pretrain"), default="none",
                    help="pretrain: start EEGNet / RED (student and teacher) from the cross-subject model of the fold's "
                         "test subject (scripts/pretrain_subjects.py, same seed); within protocol only, requires --tag")
    ap.add_argument("--n-train-sessions", type=int, choices=(1, 2, 3, 4),
                    help="limited-calibration study: use only N own training sessions (within protocol; the test and "
                         "validation sessions are unchanged; aved.data.limit_train_sessions); requires --tag")
    ap.add_argument("--set-from-sweep", metavar="SWEEP", help="prepend the overrides of the configuration selected "
                    "(by validation accuracy) in sweep SWEEP of this method; requires --tag")
    args = ap.parse_args()
    if args.set_from_sweep:
        from aved.selection import selected_overrides
        inherited = selected_overrides(ROOT / args.results_dir, args.method, args.set_from_sweep, args.protocol)
        print(f"overrides from sweep {args.set_from_sweep!r}: {' '.join(inherited)}")
        args.set = inherited + list(args.set)
    if args.init != "none" and (args.protocol != "within" or args.method == "dcpm" or args.method == "dcpm_plain"
                                or not args.tag):
        sys.exit("--init pretrain needs --protocol within, an EEGNet or RED method, and --tag")
    if args.n_train_sessions and (args.protocol != "within" or not args.tag):
        sys.exit("--n-train-sessions needs --protocol within and --tag")
    if (args.set or args.set_from_sweep) and not args.tag:
        sys.exit("--set requires --tag, so that results of different configurations are kept apart")
    if args.tag and not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        sys.exit("--tag may only contain letters, digits, '.', '_' and '-'")
    run_name = args.method + (f"@{args.tag}" if args.tag else "")

    pre_cfg = load_config(ROOT / args.preprocess_config)
    data_dir = ROOT / pre_cfg.output_dir
    params_file = data_dir / "params.json"
    if not params_file.exists():
        sys.exit(f"{params_file} not found: run `python scripts/preprocess.py` first")
    data_fp = json.loads(params_file.read_text())["config_fingerprint"]
    if data_fp != pre_cfg.fingerprint():
        sys.exit(f"preprocessed data (config {data_fp}) do not match {args.preprocess_config} "
                 f"({pre_cfg.fingerprint()}): re-run `python scripts/preprocess.py`")

    teacher_dir = None
    if args.method == "eegnet":
        cfg = yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())
        method_cfg = {"model": cfg["model"], "training": dict(cfg["training"][args.protocol])}
        apply_overrides(method_cfg, args.set)
        if args.max_epochs:
            method_cfg["training"]["max_epochs"] = args.max_epochs
        device = resolve_device(args.device)
    elif args.method in RED_METHODS:
        red = yaml.safe_load((ROOT / "configs/red.yaml").read_text())
        method_cfg = {"model": dict(yaml.safe_load((ROOT / "configs/eegnet.yaml").read_text())["model"]),
                      "training": dict(red["training"][args.protocol]), "teacher": dict(red["teacher"]),
                      "loss": dict(red["loss"]), "variant": red["variants"][args.method]}
        method_cfg["model"].update(method_cfg["variant"].get("model", {}))       # variant-specific backbone override
        method_cfg["teacher"].update(method_cfg["variant"].get("teacher", {}))   # variant-specific teacher
        apply_overrides(method_cfg, args.set)
        if args.max_epochs:
            method_cfg["training"]["max_epochs"] = args.max_epochs
            method_cfg["teacher"]["max_epochs"] = args.max_epochs
        device = resolve_device(args.device)
        teacher_key = json.dumps({k: method_cfg[k] for k in ("model", "training", "teacher")} | {"data": data_fp}
                                 | ({"init": args.init} if args.init != "none" else {})
                                 | ({"n_train_sessions": args.n_train_sessions} if args.n_train_sessions else {}),
                                 sort_keys=True)
        teacher_dir = (ROOT / args.checkpoint_dir / "teacher" / args.protocol / f"seed{args.seed}"
                       / hashlib.sha256(teacher_key.encode()).hexdigest()[:10])
    else:
        method_cfg = yaml.safe_load((ROOT / "configs/dcpm.yaml").read_text())
        method_cfg["context"] = args.method == "dcpm"
        apply_overrides(method_cfg, args.set)
        device = torch.device("cpu")

    limit_gpu_memory(device, args.max_vram_gb)
    run_dir = ROOT / args.results_dir / run_name / args.protocol / f"seed{args.seed}"
    ckpt_dir = ROOT / args.checkpoint_dir / run_name / args.protocol / f"seed{args.seed}"
    for d in (run_dir / "folds", run_dir / "predictions", run_dir / "history", ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    run_info = {
        "method": args.method, "run_name": run_name, "overrides": args.set, "protocol": args.protocol,
        "seed": args.seed, "method_config": method_cfg,
        "preprocessing_fingerprint": data_fp, "preprocessing_config": pre_cfg.to_dict(),
        "git_commit": git_commit(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "platform": platform.platform()},
        "max_epochs_override": args.max_epochs, "init": args.init, "n_train_sessions": args.n_train_sessions,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

    folds = make_folds(args.protocol, args.subjects, args.sessions)
    if args.n_train_sessions:
        folds = [limit_train_sessions(f, args.n_train_sessions) for f in folds]
    todo = [f for f in folds if args.overwrite or not (run_dir / "folds" / f"{f.name}.json").exists()]
    print(f"{run_name} / {args.protocol} / seed {args.seed} on {device}: "
          f"{len(folds)} folds selected, {len(folds) - len(todo)} already done, {len(todo)} to run")

    cache: dict[tuple, object] = {}
    for i, fold in enumerate(todo, 1):
        subjects = fold_subjects(fold)
        if subjects not in cache:
            cache.clear()
            cache[subjects] = load_dataset(data_dir, subjects)
        ds = cache[subjects]
        print(f"[{i}/{len(todo)}] fold {fold.name}", flush=True)
        init_state = None
        if args.init == "pretrain":
            path = pretrain_path(ROOT / args.checkpoint_dir, args.seed, fold.test_subjects[0])
            if not path.exists():
                sys.exit(f"{path} not found: run `python scripts/pretrain_subjects.py --seed {args.seed}` first")
            init_state = torch.load(path, map_location=device, weights_only=False)["state_dict"]
        if args.method == "eegnet":
            out = train_eegnet(fold, ds, method_cfg["model"], method_cfg["training"], device, args.seed,
                               init_state=init_state)
        elif args.method in RED_METHODS:
            if method_cfg["variant"].get("cvcd", False):
                out = train_red_cvcd(fold, ds, method_cfg, method_cfg["variant"], device, args.seed,
                                     teacher_dir / f"{fold.name}.pt")
            else:
                out = train_red(fold, ds, method_cfg, method_cfg["variant"], device, args.seed,
                                teacher_dir / f"{fold.name}.pt", init_state=init_state)
        else:
            out = train_dcpm(fold, ds, method_cfg)
        out["info"].update(device=str(device), git_commit=run_info["git_commit"])
        save_fold(fold, ds, out, run_dir, ckpt_dir)
        write_subject_results(run_dir)
    write_subject_results(run_dir)
    print(f"done -> {run_dir}")


def save_fold(fold, ds, out, run_dir: Path, ckpt_dir: Path) -> None:
    te = out["test_mask"]
    for d in (run_dir / "folds", run_dir / "predictions", run_dir / "history", ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame({
        "subject": ds.subject[te], "session": ds.session[te], "trial": ds.trial[te],
        "y": ds.y[te], "pred": out["pred"], "score": np.round(out["score"], 6),
    })
    pred.to_csv(run_dir / "predictions" / f"{fold.name}.csv", index=False)
    if out["history"]:
        pd.DataFrame(out["history"]).to_csv(run_dir / "history" / f"{fold.name}.csv", index=False)
    torch.save(out["checkpoint"], ckpt_dir / f"{fold.name}.pt")

    per_subject = {
        int(s): {"accuracy": float((g.y == g.pred).mean()), "n_test": int(len(g))}
        for s, g in pred.groupby("subject")
    }
    acc = float((pred.y == pred.pred).mean())
    record = {"fold": fold.name, "test_session": fold.test_session, "val_subjects": list(fold.val_subjects),
              "val_session": fold.val_session, "train_sessions": list(fold.train_sessions),
              "accuracy": acc, "per_subject": per_subject, **out["info"]}
    (run_dir / "folds" / f"{fold.name}.json").write_text(json.dumps(record, indent=2))
    print(f"  test accuracy {acc:.4f} (n={len(pred)})", flush=True)


def write_subject_results(run_dir: Path) -> None:
    rows = []
    for f in sorted((run_dir / "folds").glob("*.json")):
        rec = json.loads(f.read_text())
        for s, r in rec["per_subject"].items():
            rows.append({"fold": rec["fold"], "subject": int(s), "test_session": rec["test_session"],
                         "accuracy": r["accuracy"], "n_test": r["n_test"]})
    if rows:
        pd.DataFrame(rows).sort_values(["subject", "test_session"], na_position="first").to_csv(
            run_dir / "subject_results.csv", index=False)


if __name__ == "__main__":
    main()
