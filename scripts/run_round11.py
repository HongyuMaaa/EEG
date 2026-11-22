"""Round 11 (Chapter 1 within-subject upgrades): parallel, resumable, GPU-guarded runner for 168-fold evaluation.

Methods (all strictly within-subject, single lightweight EEGNet(pool2=2) at inference):
  1. eegnet@tp        : EEGNet with temporal-preserving pool2=2 (fixes 210-340 ms truncation)
  2. red_tp           : RED (single-trial critic) on EEGNet(pool2=2)
  3. red_ivrm_tp      : RED + Iso-Variance Repetition Mixing (Leave-Two-Out N2N) on EEGNet(pool2=2)
  4. eegnet_cvcd5_tp  : 5-fold full-calibration cross-validated distillation into 1 EEGNet(pool2=2)
  5. red_cvcd5_tp     : RED + 5-fold full-calibration cross-validated distillation into 1 EEGNet(pool2=2)

Usage:
    python scripts/run_round11.py --seeds 0 --workers 2 --max-vram-gb 1.2
    python scripts/run_round11.py --seeds 0 1 2 --workers 2 --max-vram-gb 1.2
    python scripts/run_round11.py --report
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALL_METHODS = ("eegnet@tp", "red_tp", "red_ivrm_tp", "eegnet_cvcd5_tp", "red_cvcd5_tp")


def query_gpu() -> tuple[float, float, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip().splitlines()[0]
        u, mu, mt = [float(x.strip()) for x in out.split(",")]
        return u, mu, mt
    except Exception:
        return 0.0, 0.0, 12288.0


def build_cmd(method_spec: str, seed: int, subjects: list[int], args) -> list[str]:
    cmd = [sys.executable, "-u", str(ROOT / "scripts/run_baseline.py"),
           "--protocol", "within", "--seed", str(seed), "--device", args.device,
           "--results-dir", args.results_dir, "--checkpoint-dir", args.checkpoint_dir,
           "--max-vram-gb", str(args.max_vram_gb),
           "--subjects", *map(str, subjects)]
    if method_spec == "eegnet@tp":
        cmd += ["--method", "eegnet", "--set", "model.pool2=2", "--tag", "tp"]
    else:
        cmd += ["--method", method_spec]
    if args.sessions:
        cmd += ["--sessions", *map(str, args.sessions)]
    if args.max_epochs:
        cmd += ["--max-epochs", str(args.max_epochs)]
    return cmd


def run_report(args) -> None:
    if not (ROOT / args.results_dir / "eegnet" / "within").is_dir():
        print(f"Skipping report: reference results not found in {args.results_dir}/eegnet/within", flush=True)
        return
    methods = ["eegnet", "red_selfteacher", *args.methods]
    for ref, out_name in (("eegnet", "compare_round11.md"), ("red_selfteacher", "compare_round11_vs_red.md")):
        cmd = [sys.executable, str(ROOT / "scripts/compare_methods.py"),
               "--protocol", "within", "--reference", ref, "--results-dir", args.results_dir,
               "--methods", *methods, "--out", str(ROOT / args.results_dir / out_name)]
        subprocess.run(cmd, cwd=ROOT, check=True)
    cmd_char = [sys.executable, str(ROOT / "scripts/char_level.py"),
                "--results-dir", args.results_dir, "--reference", "eegnet",
                "--methods", *methods, "--ds-thresholds", "0.60", "0.70", "0.80",
                "--out", str(ROOT / args.results_dir / "char_level_round11.md")]
    subprocess.run(cmd_char, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=list(ALL_METHODS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--subjects", type=int, nargs="*", default=list(range(1, 29)))
    ap.add_argument("--sessions", type=int, nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=2, help="parallel GPU jobs (2 leaves >=20%% GPU headroom on RTX 3060)")
    ap.add_argument("--max-vram-gb", type=float, default=1.2)
    ap.add_argument("--gpu-util-cap", type=float, default=78.0, help="rolling GPU-Util cap (%) to keep >=15-20%% free GPU")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if args.report:
        run_report(args)
        return

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    pace_file = log_dir / "round11_pace_ms.txt"
    pace_file.write_text("0.5")

    stop_evt = threading.Event()
    gpu_samples = []

    def monitor_loop():
        throttle = 0.5
        recent = []
        last_log = 0.0
        while not stop_evt.is_set():
            u, mu, mt = query_gpu()
            gpu_samples.append((u, mu, mt))
            recent.append(u)
            if len(recent) > 3:
                recent.pop(0)
            avg_u = sum(recent) / len(recent)
            if avg_u > args.gpu_util_cap:
                throttle = min(throttle + 2.0, 25.0)
                pace_file.write_text(f"{throttle:.1f}")
            elif avg_u < args.gpu_util_cap - 13.0 and throttle > 0.5:
                throttle = max(throttle - 1.0, 0.5)
                pace_file.write_text(f"{throttle:.1f}")
            now = time.time()
            if now - last_log >= 60.0:
                print(f"  [GPU Guard] util={u:.0f}% (avg={avg_u:.0f}%, free={100 - avg_u:.0f}%) | "
                      f"VRAM={mu:.0f}/{mt:.0f} MiB ({100 * mu / mt:.0f}%) | pace={throttle:.1f}ms", flush=True)
                last_log = now
            stop_evt.wait(2.0)

    mon = threading.Thread(target=monitor_loop, daemon=True)
    mon.start()

    mid = max(1, len(args.subjects) // 2)
    chunks = [args.subjects[:mid], args.subjects[mid:]] if len(args.subjects) > 1 else [args.subjects]

    # Seed-major order so seed 0 completes all methods first; within each seed, run methods sequentially in stages
    # (each method split into 2 parallel subject halves) so teacher caches are shared cleanly without race conditions.
    t0 = time.time()
    failed = []
    creationflags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0

    for seed in args.seeds:
        for method in args.methods:
            stage_jobs = []
            for ci, ch in enumerate(chunks, 1):
                tag = f"round11_{method.replace('@', '_')}_seed{seed}_p{ci}"
                cmd = build_cmd(method, seed, ch, args)
                stage_jobs.append((tag, cmd))
            print(f"\n[{time.strftime('%H:%M')}] Starting {method} (seed {seed}) across {len(stage_jobs)} parallel workers...", flush=True)

            def _run(job):
                tag, cmd = job
                log_path = log_dir / f"{tag}.log"
                env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", AVED_PACE_FILE=str(pace_file))
                with open(log_path, "a", encoding="utf-8") as fh:
                    rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                         env=env, creationflags=creationflags)
                print(f"  [{'OK' if rc == 0 else 'FAIL'}] {tag} (log: logs/{tag}.log)", flush=True)
                return tag, rc

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_run, j) for j in stage_jobs]
                for fut in as_completed(futs):
                    tag, rc = fut.result()
                    if rc != 0:
                        failed.append(tag)
            if failed:
                break
        if failed:
            break

    stop_evt.set()
    mon.join(timeout=2.0)
    if gpu_samples:
        us, ms = [x[0] for x in gpu_samples], [x[1] for x in gpu_samples]
        print(f"\n[GPU Guard Summary] Elapsed {(time.time() - t0) / 60:.1f} min | "
              f"Mean GPU-Util: {sum(us) / len(us):.1f}% (Mean Free GPU: {100 - sum(us) / len(us):.1f}%) | "
              f"Peak VRAM: {max(ms):.0f}/{gpu_samples[0][2]:.0f} MiB", flush=True)
    if failed:
        sys.exit(f"Failed jobs: {failed}")
    print("\nAll Round 11 jobs finished! Generating comparison tables...", flush=True)
    run_report(args)


if __name__ == "__main__":
    main()
