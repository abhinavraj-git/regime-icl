"""Run several training jobs across all visible GPUs: one job per GPU at a time, longest first.

python -m icl_drift.sweep --config configs/synth_main.yaml --models transformer,gla-none,gla-fixed,gla-data,gru --seeds 0,1
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
COST = {
    "gla-data": 0.26,
    "gla-fixed": 0.26,
    "gla-none": 0.20,
    "transformer": 0.14,
    "gru": 0.03,
}  # s/step, T4, batch 64


def plan(jobs, n_gpu):
    """Greedy balancing: give the next-longest job to the least-loaded GPU."""
    queues, load = [[] for _ in range(n_gpu)], [0.0] * n_gpu
    for job in sorted(jobs, key=lambda j: -COST.get(j[0], 0.2)):
        g = load.index(min(load))
        queues[g].append(job)
        load[g] += COST.get(job[0], 0.2)
    return queues


def run_queue(gpu, queue, config, extra, logdir):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    for model, seed in queue:
        tag = f"{Path(config).stem}-{model}-s{seed}"
        cmd = [
            sys.executable,
            "-m",
            "icl_drift.train",
            "--config",
            config,
            "--model",
            model,
            "--seed",
            str(seed),
            *extra,
        ]
        t0 = time.time()
        print(f"[gpu {gpu}] start {tag}", flush=True)
        with open(logdir / f"{tag}.log", "a") as log:
            rc = subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT
            ).returncode
        status = "done" if rc == 0 else f"FAILED rc={rc}"
        print(
            f"[gpu {gpu}] {status} {tag} in {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--gpus", type=int, default=None, help="default: all visible GPUs")
    ap.add_argument("--extra", default="", help="extra args for train, e.g. '--smoke'")
    a = ap.parse_args()
    jobs = [(m, int(s)) for s in a.seeds.split(",") for m in a.models.split(",")]
    n_gpu = a.gpus or max(1, torch.cuda.device_count())
    logdir = ROOT / "checkpoints" / "sweep_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    queues = plan(jobs, n_gpu)
    for g, q in enumerate(queues):
        print(f"gpu {g}: {q}", flush=True)
    threads = [
        threading.Thread(
            target=run_queue, args=(g, q, a.config, a.extra.split(), logdir)
        )
        for g, q in enumerate(queues)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("sweep finished", flush=True)


if __name__ == "__main__":
    main()
