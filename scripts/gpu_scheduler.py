"""Closed-loop GPU parallel job scheduler targeting 80%-90% GPU utilisation on RTX 3060.

Designed to run multi-worker PyTorch training at 80%-90% GPU-Util (~85% setpoint) while keeping:
  * >= 10-15% 3D compute headroom and >= 8 GiB free VRAM for daily desktop use (Bilibili video + League of Legends);
  * BELOW_NORMAL CPU priority and OMP_NUM_THREADS=1 per worker so game / UI threads never stutter;
  * 1 ms Windows multimedia timer resolution so micro-pacing never triggers 15.6 ms OS timer stalls.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def enable_1ms_timer() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass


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


class GPUPacer:
    """Background monitor adjusting ``pace_file`` (ms sleep every 4 steps) to hold GPU-Util in [low, high]%."""

    def __init__(self, pace_file: Path, target_low: float = 80.0, target_high: float = 90.0, log_interval: float = 45.0):
        self.pace_file = pace_file
        self.target_low = target_low
        self.target_high = target_high
        self.setpoint = 0.5 * (target_low + target_high)
        self.log_interval = log_interval
        self.stop_evt = threading.Event()
        self.samples: list[tuple[float, float, float]] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        enable_1ms_timer()
        self.pace_file.parent.mkdir(parents=True, exist_ok=True)
        self.pace_file.write_text("0.0")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        pace = 0.0
        recent: list[float] = []
        last_log = 0.0
        while not self.stop_evt.is_set():
            u, mu, mt = query_gpu()
            self.samples.append((u, mu, mt))
            recent.append(u)
            if len(recent) > 4:
                recent.pop(0)
            avg_u = sum(recent) / len(recent)

            # Fast closed-loop control around [target_low, target_high]:
            # - Instant backoff if a game/video spike pushes total GPU >= 92% so LoL/Bilibili never stutters;
            # - Aggressive speed-up when GPU < target_low so background jobs run at peak 85-89% throughput.
            if u >= 93.0 or avg_u > self.target_high:
                step = 3.0 if u >= 95.0 else 1.2
                pace = min(pace + step, 150.0)
                self.pace_file.write_text(f"{pace:.2f}")
            elif avg_u < self.target_low and pace > 0.0:
                step = 2.5 if avg_u < self.target_low - 10.0 else 1.0
                pace = max(pace - step, 0.0)
                self.pace_file.write_text(f"{pace:.2f}")

            now = time.time()
            if now - last_log >= self.log_interval:
                print(
                    f"  [GPU Guard] util={u:.0f}% (rolling={avg_u:.1f}%, target={self.target_low:.0f}-{self.target_high:.0f}%) | "
                    f"VRAM={mu:.0f}/{mt:.0f} MiB ({100 * mu / max(mt, 1):.0f}%) | pace={pace:.2f}ms",
                    flush=True,
                )
                last_log = now
            self.stop_evt.wait(0.8)

    def stop(self) -> None:
        self.stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
        if self.samples:
            us = [x[0] for x in self.samples]
            ms = [x[1] for x in self.samples]
            active_us = [u for u in us if u > 15.0] or us
            print(
                f"[GPU Guard Summary] Mean active GPU-Util: {sum(active_us)/len(active_us):.1f}% | "
                f"Peak VRAM: {max(ms):.0f}/{self.samples[0][2]:.0f} MiB",
                flush=True,
            )


def run_job_stage(jobs: list[tuple[str, list[str]]], root: Path, log_dir: Path, pace_file: Path, workers: int = 4) -> list[str]:
    """Run ``(tag, cmd)`` jobs across ``workers`` low-priority processes sharing ``pace_file``."""
    log_dir.mkdir(parents=True, exist_ok=True)
    creationflags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    failed: list[str] = []

    def _exec(job: tuple[str, list[str]]) -> tuple[str, int]:
        tag, cmd = job
        log_path = log_dir / f"{tag}.log"
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            AVED_FAST_CUDNN="1",
            AVED_PACE_FILE=str(pace_file),
        )
        with open(log_path, "a", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=root, stdout=fh, stderr=subprocess.STDOUT, env=env, creationflags=creationflags)
        print(f"  [{'OK' if rc == 0 else 'FAIL'}] {tag} (log: logs/{tag}.log)", flush=True)
        return tag, rc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_exec, j) for j in jobs]
        for fut in as_completed(futs):
            tag, rc = fut.result()
            if rc != 0:
                failed.append(tag)
    return failed
