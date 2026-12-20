"""Evaluation on the fixed grid. One row per (method, cell) in results/runs.csv.

python -m icl_drift.evaluate baselines              # 16-cell table for all classical baselines
python -m icl_drift.evaluate recovery               # excess-MSE curves after a forced jump
add --quick --dry-run for a fast smoke test that logs nothing
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from icl_drift import runlog
from icl_drift.baselines.kalman import kalman_ar1, tune_kalman
from icl_drift.baselines.rls import rls, rolling_ridge, tune_rls, tune_ridge
from icl_drift.data.synthetic import EVAL_RHO, eval_cells, make_cell, make_recovery_set
from icl_drift.metrics import r2, recovery_curve, summarize


def tune_all(cell, L, n_val, T, d):
    """Tune every classical baseline on the validation split only."""
    xv, yv, _, _ = make_cell(cell, n_val, T, d, split="val")
    s = L + 16
    score = lambda p: r2(yv[:, s:], p[:, s:])
    return dict(
        kalman_tuned=tune_kalman(xv, yv, L, score),
        rls=tune_rls(xv, yv, L, score),
        ridge=tune_ridge(xv, yv, L, score),
    )


def baseline_preds(x, y, true_rho, true_snr, L, tuned):
    kt, r, g = tuned["kalman_tuned"], tuned["rls"], tuned["ridge"]
    return {
        "zero": np.zeros_like(y),
        "kalman": kalman_ar1(x, y, true_rho, true_snr, L),  # true parameters
        "kalman_tuned": kalman_ar1(x, y, kt["rho"], kt["snr"], L),
        "rls": rls(x, y, r["lam"], L, r["p0"]),
        "ridge": rolling_ridge(x, y, g["window"], L, g["alpha"]),
    }


def run_baselines(n, n_val, T, d, L, n_boot, dry):
    start, dev = L + 16, runlog.device_name("cpu")
    ids = {}
    rows = []
    for cell in eval_cells():
        t0 = time.time()
        tuned = tune_all(cell, L, n_val, T, d)
        x, y, w, clean = make_cell(cell, n, T, d, split="eval")
        preds = baseline_preds(x, y, cell.params["rho"], cell.snr, L, tuned)
        preds["oracle"] = clean
        wall = time.time() - t0
        line = []
        for name, p in preds.items():
            ids.setdefault(name, runlog.new_run_id(name))
            m = summarize(y, p, clean, preds["kalman"], start, n_boot)
            rows.append(
                dict(
                    run_id=ids[name],
                    device=dev,
                    config="baselines",
                    model=name,
                    seed=0,
                    steps=0,
                    wall_time_s=f"{wall:.1f}",
                    cell=cell.name,
                    L=L,
                    n_seq=n,
                    params=json.dumps(tuned.get(name, {})),
                    **m,
                )
            )
            line.append(f"{name}={100 * m['r2']:6.3f}%")
        print(f"{cell.name:22s} " + " ".join(line) + f"  ({wall:.0f}s)", flush=True)
    if not dry:
        runlog.log_runs(rows)
        print(f"logged {len(rows)} rows to {runlog.RUNS_CSV}")


def run_recovery(n, n_val, T, d, L, dry):
    jcell = next(c for c in eval_cells() if c.name == "jumps-gauss@snr0.1")
    tuned = tune_all(jcell, L, n_val, T, d)
    x, y, w, clean = make_recovery_set(n, T, d)
    preds = baseline_preds(x, y, EVAL_RHO, 0.1, L, tuned)
    preds["rls_fast"] = rls(x, y, 0.95, L, 0.25)
    preds["rls_slow"] = rls(x, y, 0.999, L, 0.25)
    for name, p in preds.items():
        if name == "zero":
            continue
        curve = recovery_curve(y, p, clean)
        print(
            f"{name:13s} excess MSE: first 20 steps {curve[:20].mean():.4f} | steps 60-128 {curve[60:].mean():.4f}"
        )
        if not dry:
            runlog.log_curve(
                runlog.new_run_id(name), name, "recovery", np.arange(len(curve)), curve
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baselines", "recovery"])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--L", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="small sizes for a smoke test")
    ap.add_argument("--dry-run", action="store_true", help="print only, write nothing")
    a = ap.parse_args()
    if a.quick:
        a.n, a.n_val, a.n_boot = 200, 100, 200
    if a.what == "baselines":
        run_baselines(a.n, a.n_val, a.T, a.d, a.L, a.n_boot, a.dry_run)
    else:
        run_recovery(a.n, a.n_val, a.T, a.d, a.L, a.dry_run)


if __name__ == "__main__":
    main()
