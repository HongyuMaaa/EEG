"""GPU-guarded parallel launcher for Defense-Bulletproof Patches 1-3 (3 seeds x 28 subjects)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gpu_scheduler import GPUPacer, run_job_stage  # noqa: E402
from run_verify_all import split_subjects  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--target-low", type=float, default=82.0)
    ap.add_argument("--target-high", type=float, default=89.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    log_dir = ROOT / "logs"
    pace_file = log_dir / "defense_pace_ms.txt"
    pacer = GPUPacer(pace_file, target_low=args.target_low, target_high=args.target_high, log_interval=30.0)
    pacer.start()

    chunks = split_subjects(list(range(1, 29)), args.workers)
    t0 = time.time()
    try:
        for sd in args.seeds:
            jobs = [
                (f"defense_s{sd}_p{ci}", [
                    sys.executable, "-u", str(ROOT / "scripts/run_defense_patches.py"),
                    "--seed", str(sd), "--device", "cuda", "--max-vram-gb", "1.00",
                    "--subjects", *map(str, ch),
                ])
                for ci, ch in enumerate(chunks, 1)
            ]
            st = time.time()
            print(f"\n=== [{time.strftime('%H:%M:%S')}] Starting Defense Patches 1-3 (seed {sd}, {args.workers} workers) ===", flush=True)
            failed = run_job_stage(jobs, ROOT, log_dir, pace_file, workers=args.workers)
            print(f"=== Completed seed {sd} in {(time.time() - st)/60:.1f} min ===", flush=True)
            if failed:
                sys.exit(f"Failed jobs: {failed}")
    finally:
        pacer.stop()
    print(f"\nALL DEFENSE PATCHES 1-3 COMPLETED IN {(time.time() - t0)/60:.1f} MIN!", flush=True)


if __name__ == "__main__":
    main()
