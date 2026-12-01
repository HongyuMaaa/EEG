"""Master verification runner for Chapters 1 and 2 on RTX 3060 (targets 80%-90% GPU utilisation).

Stages:
  ch1_core   : Chapter 1 Directions 1 & 2 (fpd_tp, fpd_selfinput_tp, red_v2_tp on 168 folds; fpd_avg_tp & oof_kd_tp on 56 folds)
  ch1_cvcd   : Chapter 1 Direction 3 (fpd_cvcd5_tp on 168 folds, plus multi-seed fpd_tp / fpd_cvcd5_tp)
  ch2_zero   : Chapter 2 Direction 4A zero-shot LOSO (ea_eegnet_loso, eegnet_tp_loso, syea_eegnet_tp_loso, syea_mirmix_tp_loso, lrmoe_v2_loso)
  ch2_adapt  : Chapter 2 Direction 4B label-free routing & Co-RAPL single-model distillation (eegnet_p8 and syea_tp, 3 seeds)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gpu_scheduler import GPUPacer, run_job_stage  # noqa: E402


def split_subjects(subjects: list[int], n_chunks: int) -> list[list[int]]:
    chunks = [[] for _ in range(n_chunks)]
    for idx, s in enumerate(subjects):
        chunks[idx % n_chunks].append(s)
    return [c for c in chunks if c]


def ch1_jobs(
    method: str,
    seed: int,
    chunks: list[list[int]],
    max_vram: float,
    sessions: list[int] | None = None,
    n_train_sessions: int | None = None,
    extra_set: list[str] | None = None,
    run_tag: str | None = None,
) -> list[tuple[str, list[str]]]:
    jobs = []
    suffix = f"_{run_tag}" if run_tag else ""
    for ci, ch in enumerate(chunks, 1):
        tag = f"verify_{method}{suffix}_s{seed}_p{ci}"
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts/run_baseline.py"),
            "--protocol", "within", "--method", method, "--seed", str(seed),
            "--device", "cuda", "--max-vram-gb", f"{max_vram:.2f}",
            "--subjects", *map(str, ch),
        ]
        if sessions:
            cmd += ["--sessions", *map(str, sessions)]
        if n_train_sessions:
            cmd += ["--n-train-sessions", str(n_train_sessions)]
        if extra_set:
            cmd += ["--set", *extra_set]
        if run_tag:
            cmd += ["--tag", run_tag]
        jobs.append((tag, cmd))
    return jobs


def ch2_zero_jobs(method: str, seed: int, chunks: list[list[int]], max_vram: float) -> list[tuple[str, list[str]]]:
    jobs = []
    for ci, ch in enumerate(chunks, 1):
        tag = f"verify_{method}_s{seed}_p{ci}"
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts/run_ch2_verify.py"),
            "--mode", "zero_shot", "--method", method, "--seed", str(seed),
            "--device", "cuda", "--max-vram-gb", f"{max_vram:.2f}",
            "--subjects", *map(str, ch),
        ]
        jobs.append((tag, cmd))
    return jobs


def ch2_adapt_jobs(backbone: str, seed: int, chunks: list[list[int]], max_vram: float) -> list[tuple[str, list[str]]]:
    jobs = []
    for ci, ch in enumerate(chunks, 1):
        tag = f"verify_adapt_{backbone}_s{seed}_p{ci}"
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts/run_ch2_verify.py"),
            "--mode", "adapt_rcr", "--backbone", backbone, "--seed", str(seed),
            "--device", "cuda", "--max-vram-gb", f"{max_vram:.2f}",
            "--subjects", *map(str, ch),
        ]
        jobs.append((tag, cmd))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("fast_breadth", "final_complete", "ch1_core", "ch1_cvcd", "ch2_zero", "ch2_adapt", "multiseed", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4, help="parallel GPU worker processes (4 hits 80-89%% smoothly on RTX 3060)")
    ap.add_argument("--max-vram-gb", type=float, default=1.0)
    ap.add_argument("--target-low", type=float, default=80.0)
    ap.add_argument("--target-high", type=float, default=89.0)
    args = ap.parse_args()

    log_dir = ROOT / "logs"
    pace_file = log_dir / "verify_pace_ms.txt"
    pacer = GPUPacer(pace_file, target_low=args.target_low, target_high=args.target_high, log_interval=30.0)
    pacer.start()

    chunks = split_subjects(list(range(1, 29)), args.workers)
    chunks_moe = split_subjects(list(range(1, 29)), max(1, args.workers // 2))   # 6-expert MoE uses 2 workers to stay <= 89% GPU
    stages: list[tuple[str, list[tuple[str, list[str]]]]] = []

    if args.stage in ("fast_breadth", "all"):
        # 1. Chapter 2 Direction 4A: Zero-shot LOSO (28 subjects, seed 0; completed methods skip immediately)
        for m in ("ea_eegnet_loso", "eegnet_tp_loso", "syea_eegnet_tp_loso", "symnorm_mirmix_tp_loso", "lrmoe_v2_loso"):
            ch_use = chunks_moe if m == "lrmoe_v2_loso" else chunks
            stages.append((f"{m} (seed 0, 28 LOSO folds)", ch2_zero_jobs(m, 0, ch_use, 1.4)))
        # 2. Chapter 2 Direction 4B: Calibrated RCR + Co-RAPL + Single-Model Distillation (28 subjects, seed 0)
        stages.append(("adapt_rcr eegnet_p8 (seed 0, 28 subjects)", ch2_adapt_jobs("eegnet_p8", 0, chunks, 1.4)))
        stages.append(("adapt_rcr global_tp (seed 0, 28 subjects)", ch2_adapt_jobs("global_tp", 0, chunks, 1.4)))
        # 3. Chapter 1 Directions 1 & 2 remaining seed-0 runs (resumes completed folds automatically)
        for m in ("fpd_tp", "fpd_selfinput_tp", "red_v2_tp"):
            stages.append((f"{m} (seed 0, 168 folds)", ch1_jobs(m, 0, chunks, args.max_vram_gb)))
        for m in ("fpd_avg_tp", "oof_kd_tp"):
            stages.append((f"{m} (seed 0, 28 subjects session 1)", ch1_jobs(m, 0, chunks, args.max_vram_gb, sessions=[1])))
        # 4. Chapter 1 Direction 3: 1-session scarce calibration on pool2=2 + full-calibration CVCD5 FPD
        stages.append(("eegnet@tp_cal1 (seed 0, 168 folds)",
                       ch1_jobs("eegnet", 0, chunks, args.max_vram_gb, n_train_sessions=1, extra_set=["model.pool2=2"], run_tag="tp_cal1")))
        stages.append(("fpd_tp@cal1 (seed 0, 168 folds)",
                       ch1_jobs("fpd_tp", 0, chunks, args.max_vram_gb, n_train_sessions=1, run_tag="cal1")))
        stages.append(("fpd_cvcd5_tp (seed 0, 168 folds)", ch1_jobs("fpd_cvcd5_tp", 0, chunks, args.max_vram_gb)))

    if args.stage == "final_complete":
        # 1. Finish remaining 40 folds of fpd_tp@cal1 + compare red_tp@cal1 on 1 session
        stages.append(("fpd_tp@cal1 (seed 0, 168 folds)",
                       ch1_jobs("fpd_tp", 0, chunks, args.max_vram_gb, n_train_sessions=1, run_tag="cal1")))
        stages.append(("red_tp@cal1 (seed 0, 168 folds)",
                       ch1_jobs("red_tp", 0, chunks, args.max_vram_gb, n_train_sessions=1, run_tag="cal1")))
        # 2. Direction 3: Full-calibration 5-fold cross-validated FPD into 1 EEGNet (seed 0, 168 folds)
        stages.append(("fpd_cvcd5_tp (seed 0, 168 folds)", ch1_jobs("fpd_cvcd5_tp", 0, chunks, args.max_vram_gb)))
        # 3. 3-seed confirmation (seeds 1 & 2) for our headline Chapter 2 & Chapter 1 winners
        for sd in (1, 2):
            stages.append((f"eegnet_tp_loso (seed {sd}, 28 LOSO folds)", ch2_zero_jobs("eegnet_tp_loso", sd, chunks, 1.4)))
            stages.append((f"adapt_rcr eegnet_p8 (seed {sd}, 28 subjects)", ch2_adapt_jobs("eegnet_p8", sd, chunks, 1.4)))
            stages.append((f"adapt_rcr global_tp (seed {sd}, 28 subjects)", ch2_adapt_jobs("global_tp", sd, chunks, 1.4)))
            stages.append((f"fpd_tp (seed {sd}, 168 folds)", ch1_jobs("fpd_tp", sd, chunks, args.max_vram_gb)))

    if args.stage == "ch1_core":
        for m in ("fpd_tp", "fpd_selfinput_tp", "red_v2_tp"):
            stages.append((f"{m} (seed 0, 168 folds)", ch1_jobs(m, 0, chunks, args.max_vram_gb)))
        for m in ("fpd_avg_tp", "oof_kd_tp"):
            stages.append((f"{m} (seed 0, 28 subjects session 1)", ch1_jobs(m, 0, chunks, args.max_vram_gb, sessions=[1])))

    if args.stage == "ch1_cvcd":
        for sd in (0, 1, 2):
            stages.append((f"fpd_cvcd5_tp (seed {sd}, 168 folds)", ch1_jobs("fpd_cvcd5_tp", sd, chunks, args.max_vram_gb)))

    if args.stage == "ch2_zero":
        for sd in (0, 1, 2):
            for m in ("ea_eegnet_loso", "eegnet_tp_loso", "syea_eegnet_tp_loso", "syea_mirmix_tp_loso", "lrmoe_v2_loso"):
                stages.append((f"{m} (seed {sd}, 28 LOSO folds)", ch2_zero_jobs(m, sd, chunks, args.max_vram_gb)))

    if args.stage == "ch2_adapt":
        for sd in (0, 1, 2):
            stages.append((f"adapt_rcr eegnet_p8 (seed {sd})", ch2_adapt_jobs("eegnet_p8", sd, chunks, args.max_vram_gb)))
            stages.append((f"adapt_rcr syea_tp (seed {sd})", ch2_adapt_jobs("syea_tp", sd, chunks, args.max_vram_gb)))

    if args.stage in ("multiseed", "all"):
        for sd in (1, 2):
            for m in ("ea_eegnet_loso", "eegnet_tp_loso", "syea_eegnet_tp_loso", "syea_mirmix_tp_loso", "lrmoe_v2_loso"):
                stages.append((f"{m} (seed {sd}, 28 LOSO folds)", ch2_zero_jobs(m, sd, chunks, args.max_vram_gb)))
            stages.append((f"adapt_rcr eegnet_p8 (seed {sd})", ch2_adapt_jobs("eegnet_p8", sd, chunks, args.max_vram_gb)))
            stages.append((f"adapt_rcr syea_tp (seed {sd})", ch2_adapt_jobs("syea_tp", sd, chunks, args.max_vram_gb)))
            stages.append((f"fpd_tp (seed {sd}, 168 folds)", ch1_jobs("fpd_tp", sd, chunks, args.max_vram_gb)))
            stages.append((f"fpd_cvcd5_tp (seed {sd}, 168 folds)", ch1_jobs("fpd_cvcd5_tp", sd, chunks, args.max_vram_gb)))

    t0 = time.time()
    try:
        for title, jobs in stages:
            st = time.time()
            print(f"\n=== [{time.strftime('%H:%M:%S')}] Starting stage: {title} ({len(jobs)} workers) ===", flush=True)
            failed = run_job_stage(jobs, ROOT, log_dir, pace_file, workers=args.workers)
            print(f"=== Completed {title} in {(time.time() - st)/60:.1f} min ===", flush=True)
            if failed:
                sys.exit(f"Aborted due to failed jobs: {failed}")
    finally:
        pacer.stop()
    print(f"\nAll requested stages finished in {(time.time() - t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
