"""Master high-speed sequential runner for Items 1 -> 2 -> 3 on RTX 3060 (targets 83%-89% GPU-Util).

Executes strictly in user-requested order:
  1. Item 1: Chapter 2 Unlabelled Budget Curve (4, 8, 16, 32, 48 chars) & Causal Online Block-Streaming Speller (3 seeds)
  2. Item 2: Paper-Settings Faithful DCPM + xDAWN-TSLR + ShallowConvNet + EEGConformer + Conformer-FPD + Conformer-CoRAPL-Distill1
  3. Item 3: Cross-Chapter Pretrained pool2=2 Scarce-Calibration Pareto Curve (cal1/cal2/full, 3 seeds) & Ch1-FPD -> Ch2 Experts

Automatically regulates total system GPU utilisation to 83%-89% (instantly backing off within 0.8s if Bilibili / League of
Legends uses GPU compute, and keeping >= 7.5 GiB VRAM free at all times).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gpu_scheduler import GPUPacer, run_job_stage  # noqa: E402
from run_verify_all import ch1_jobs, split_subjects  # noqa: E402


def item1_jobs(seed: int, chunks: list[list[int]], max_vram: float) -> list[tuple[str, list[str]]]:
    return [
        (f"item1_stream_s{seed}_p{ci}", [
            sys.executable, "-u", str(ROOT / "scripts/run_item1_streaming.py"),
            "--seed", str(seed), "--device", "cuda", "--max-vram-gb", f"{max_vram:.2f}",
            "--subjects", *map(str, ch),
        ])
        for ci, ch in enumerate(chunks, 1)
    ]


def item2_gpu_jobs(task: str, protocol: str, seed: int, chunks: list[list[int]], max_vram: float) -> list[tuple[str, list[str]]]:
    return [
        (f"item2_{task}_{protocol}_s{seed}_p{ci}", [
            sys.executable, "-u", str(ROOT / "scripts/run_item2_baselines.py"),
            "--task", task, "--protocol", protocol, "--seed", str(seed),
            "--device", "cuda", "--max-vram-gb", f"{max_vram:.2f}",
            "--subjects", *map(str, ch),
        ])
        for ci, ch in enumerate(chunks, 1)
    ]


def item3_jobs(task: str, seed: int, chunks: list[list[int]], max_vram: float, extra: list[str] | None = None) -> list[tuple[str, list[str]]]:
    suffix = "_" + "_".join(x.lstrip("-").replace("@", "_") for x in (extra or [])[:2]) if extra else ""
    return [
        (f"item3_{task}{suffix}_s{seed}_p{ci}", [
            sys.executable, "-u", str(ROOT / "scripts/run_item3_bridge.py"),
            "--task", task, "--seed", str(seed), "--device", "cuda", "--max-vram-gb", f"{max_vram:.2f}",
            *(extra or []), "--subjects", *map(str, ch),
        ])
        for ci, ch in enumerate(chunks, 1)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", choices=("1", "2", "3"), default=["1", "2", "3"])
    ap.add_argument("--workers", type=int, default=6, help="6 low-priority GPU workers hit 85-89%% smoothly")
    ap.add_argument("--target-low", type=float, default=83.0)
    ap.add_argument("--target-high", type=float, default=89.0)
    args = ap.parse_args()

    log_dir = ROOT / "logs"
    pace_file = log_dir / "complete_pace_ms.txt"
    pacer = GPUPacer(pace_file, target_low=args.target_low, target_high=args.target_high, log_interval=40.0)
    pacer.start()

    chunks6 = split_subjects(list(range(1, 29)), args.workers)
    chunks5 = split_subjects(list(range(1, 29)), min(5, args.workers))
    chunks4 = split_subjects(list(range(1, 29)), min(4, args.workers))

    stages: list[tuple[str, int, list[tuple[str, list[str]]]]] = []

    if "1" in args.items:
        for sd in (0, 1, 2):
            stages.append((f"[Item 1] Ch2 Budget Curve & Online Streaming (seed {sd}, 28 subjects)",
                           min(5, args.workers), item1_jobs(sd, chunks5, 0.95)))

    if "2" in args.items:
        stages.append(("[Item 2A] Parallel Paper-Settings EDF Preprocess (2-70 Hz, no CAR)", 4, [
            (f"item2_prep_dcpm_p{ci}", [sys.executable, "-u", str(ROOT / "scripts/run_item2_baselines.py"),
                                        "--task", "preprocess_dcpm_paper", "--device", "cpu",
                                        "--subjects", *map(str, ch)])
            for ci, ch in enumerate(chunks4, 1)
        ]))
        stages.append(("[Item 2A] Faithful Paper-Settings DCPM (within & loso)", 1, [
            ("item2_faithful_dcpm", [sys.executable, "-u", str(ROOT / "scripts/run_item2_baselines.py"),
                                     "--task", "faithful_dcpm", "--device", "cpu"])
        ]))
        stages.append(("[Item 2B] xDAWN + Riemannian Tangent-Space LR (within & loso)", 4, [
            *[
                (f"item2_xdawn_within_p{ci}", [sys.executable, "-u", str(ROOT / "scripts/run_item2_baselines.py"),
                                               "--task", "xdawn_tslr", "--protocol", "within", "--device", "cpu",
                                               "--subjects", *map(str, ch)])
                for ci, ch in enumerate(chunks4, 1)
            ],
            ("item2_xdawn_loso", [sys.executable, "-u", str(ROOT / "scripts/run_item2_baselines.py"),
                                  "--task", "xdawn_tslr", "--protocol", "loso", "--device", "cpu"]),
        ]))
        for sd in (0, 1, 2):
            stages.append((f"[Item 2C] ShallowConvNet within (seed {sd})", args.workers,
                           item2_gpu_jobs("shallowconvnet", "within", sd, chunks6, 0.95)))
            stages.append((f"[Item 2C] ShallowConvNet loso (seed {sd})", 4,
                           item2_gpu_jobs("shallowconvnet", "loso", sd, chunks4, 1.15)))
            stages.append((f"[Item 2D] EEGConformer within (seed {sd})", args.workers,
                           item2_gpu_jobs("eegconformer", "within", sd, chunks6, 0.95)))
            stages.append((f"[Item 2D] EEGConformer + FPD within (seed {sd})", args.workers,
                           item2_gpu_jobs("conformer_fpd", "within", sd, chunks6, 0.95)))
            stages.append((f"[Item 2D] EEGConformer loso (seed {sd})", 4,
                           item2_gpu_jobs("eegconformer", "loso", sd, chunks4, 1.15)))
        # Model-agnostic Ch2 Co-RAPL-Distill1 on EEGConformer (seed 0 full 28 LOSO subjects; 9 Transformer experts/subj)
        stages.append(("[Item 2E] EEGConformer + Calibrated RCR + Co-RAPL-Distill1 (seed 0, 28 subjects)",
                       4, item2_gpu_jobs("conformer_adapt", "loso", 0, chunks4, 1.15)))

    if "3" in args.items:
        for sd in (0, 1, 2):
            stages.append((f"[Item 3A] LOSO Pretrain eegnet@tp (seed {sd}, 28 subjects)",
                           min(5, args.workers), item3_jobs("pretrain_tp", sd, chunks5, 0.95)))
        # Complete seeds 1 & 2 of scratch tp_cal1, fpd_tp@cal1, red_tp@cal1 so all cal1 numbers are 3-seed!
        for sd in (1, 2):
            stages.append((f"[Item 3A] Scratch eegnet@tp_cal1 (seed {sd})", args.workers,
                           ch1_jobs("eegnet", sd, chunks6, 0.90, n_train_sessions=1, extra_set=["model.pool2=2"], run_tag="tp_cal1")))
            stages.append((f"[Item 3A] Scratch fpd_tp@cal1 (seed {sd})", args.workers,
                           ch1_jobs("fpd_tp", sd, chunks6, 0.90, n_train_sessions=1, run_tag="cal1")))
            stages.append((f"[Item 3A] Scratch red_tp@cal1 (seed {sd})", args.workers,
                           ch1_jobs("red_tp", sd, chunks6, 0.90, n_train_sessions=1, run_tag="cal1")))
        # Pretrained Ch2 -> Ch1 scarce & full calibration across all 3 seeds!
        for sd in (0, 1, 2):
            stages.append((f"[Item 3A] Pretrained eegnet@ft_tp_cal1 (seed {sd})", args.workers,
                           item3_jobs("ft_within", sd, chunks6, 0.90,
                                      ["--method", "eegnet", "--run-name", "eegnet@ft_tp_cal1", "--n-train-sessions", "1"])))
            stages.append((f"[Item 3A] Pretrained fpd_tp@ft_cal1 (seed {sd})", args.workers,
                           item3_jobs("ft_within", sd, chunks6, 0.90,
                                      ["--method", "fpd_tp", "--run-name", "fpd_tp@ft_cal1", "--n-train-sessions", "1"])))
            stages.append((f"[Item 3A] Pretrained red_tp@ft_cal1 (seed {sd})", args.workers,
                           item3_jobs("ft_within", sd, chunks6, 0.90,
                                      ["--method", "red_tp", "--run-name", "red_tp@ft_cal1", "--n-train-sessions", "1"])))
            stages.append((f"[Item 3A] Pretrained red_tp@ft_cal2 (seed {sd})", args.workers,
                           item3_jobs("ft_within", sd, chunks6, 0.90,
                                      ["--method", "red_tp", "--run-name", "red_tp@ft_cal2", "--n-train-sessions", "2"])))
            stages.append((f"[Item 3A] Pretrained red_tp@ft (4 sessions, seed {sd})", args.workers,
                           item3_jobs("ft_within", sd, chunks6, 0.90,
                                      ["--method", "red_tp", "--run-name", "red_tp@ft"])))
        # Ch1 FPD -> Ch2 Source Experts (seed 0, 28 subjects)
        stages.append(("[Item 3B] Ch1 FPD-tp Source Experts -> Ch2 Co-RAPL-Distill1 (seed 0, 28 subjects)",
                       4, item3_jobs("ch1_fpd_to_ch2", 0, chunks4, 1.15)))

    t0 = time.time()
    try:
        for title, w_cnt, jobs in stages:
            st = time.time()
            print(f"\n=== [{time.strftime('%H:%M:%S')}] Starting {title} ({w_cnt} workers) ===", flush=True)
            failed = run_job_stage(jobs, ROOT, log_dir, pace_file, workers=w_cnt)
            print(f"=== Completed {title} in {(time.time() - st)/60:.1f} min ===", flush=True)
            if failed:
                sys.exit(f"Aborted due to failed jobs: {failed}")
    finally:
        pacer.stop()
    print(f"\nALL ITEMS 1-3 COMPLETED IN {(time.time() - t0)/60:.1f} MIN!", flush=True)


if __name__ == "__main__":
    main()
