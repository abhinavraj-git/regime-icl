"""Evaluation on the fixed grid. One row per (method, cell) in results/runs.csv.

python -m icl_drift.evaluate baselines                       # 16-cell table for the classical baselines
python -m icl_drift.evaluate baselines --only kalman_jump,kalman_robust   # add new baselines, log only those
python -m icl_drift.evaluate recovery                        # excess-MSE curves after a forced jump
python -m icl_drift.evaluate model --ckpt path/to/final.pt   # score a trained model on the eval grid
add --quick --dry-run for a fast smoke test that logs nothing
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from icl_drift import runlog
from icl_drift.baselines.kalman import kalman_ar1, tune_kalman
from icl_drift.baselines.rls import rls, rolling_ridge, tune_rls, tune_ridge
from icl_drift.baselines.robust import kalman_rj, tune_robust
from icl_drift.data.synthetic import (
    EVAL_P_JUMP,
    EVAL_RHO,
    eval_cells,
    make_cell,
    make_recovery_set,
)
from icl_drift.metrics import r2, recovery_curve, summarize
from icl_drift.models.backbone import build_model
from icl_drift.tokens import make_tokens


# ---------- shared helpers ----------


def auto_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def cell_by_name(name):
    for c in eval_cells():
        if c.name == name:
            return c
    raise KeyError(f"unknown cell {name}")


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"], 2 * cfg["d"] + 2, cfg["dm"], cfg["nl"], cfg["nh"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict(model, x, y, L, device, batch=64):
    """Run a model over numpy sequences; returns float64 predictions (N, T)."""
    out = []
    for i in range(0, len(x), batch):
        xb = torch.tensor(x[i : i + batch], dtype=torch.float32, device=device)
        yb = torch.tensor(y[i : i + batch], dtype=torch.float32, device=device)
        out.append(model(make_tokens(xb, yb, L)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ---------- classical baselines ----------


BASELINES = (
    "zero",
    "kalman",
    "kalman_tuned",
    "rls",
    "ridge",
    "kalman_jump",  # jump-aware (GPB1/IMM) Kalman with the TRUE rho, snr, p_jump
    "kalman_robust",  # jump-aware + Huber Kalman, all four parameters tuned on validation
    "oracle",
)
# what each method needs tuned first (kalman_robust starts from tuned plain Kalman)
_NEEDS_TUNING = {
    "kalman_tuned": ["kalman_tuned"],
    "rls": ["rls"],
    "ridge": ["ridge"],
    "kalman_robust": ["kalman_tuned", "kalman_robust"],
}


def parse_only(only):
    if only in (None, "all"):
        return list(BASELINES)
    names = [n.strip() for n in only.split(",") if n.strip()]
    bad = [n for n in names if n not in BASELINES]
    if bad:
        raise SystemExit(f"unknown baseline(s) {bad}; choose from {list(BASELINES)}")
    return names


def tune_all(cell, L, n_val, T, d, names=BASELINES):
    """Tune the requested classical baselines on the validation split only."""
    need = {k for n in names for k in _NEEDS_TUNING.get(n, [])}
    if not need:
        return {}
    xv, yv, _, _ = make_cell(cell, n_val, T, d, split="val")
    s = L + 16
    score = lambda p: r2(yv[:, s:], p[:, s:])
    tuned = {}
    if "kalman_tuned" in need:
        tuned["kalman_tuned"] = tune_kalman(xv, yv, L, score)
    if "rls" in need:
        tuned["rls"] = tune_rls(xv, yv, L, score)
    if "ridge" in need:
        tuned["ridge"] = tune_ridge(xv, yv, L, score)
    if "kalman_robust" in need:
        tuned["kalman_robust"] = tune_robust(xv, yv, L, score, tuned["kalman_tuned"])
    return tuned


def baseline_preds(x, y, true_rho, true_snr, true_p_jump, L, tuned, names=BASELINES):
    """Predictions for the requested baselines. Plain Kalman is always included: it is the
    reference for frac_kalman. 'oracle' needs the clean target, so the caller adds it."""
    makers = {
        "zero": lambda: np.zeros_like(y),
        "kalman_tuned": lambda: kalman_ar1(
            x, y, tuned["kalman_tuned"]["rho"], tuned["kalman_tuned"]["snr"], L
        ),
        "rls": lambda: rls(x, y, tuned["rls"]["lam"], L, tuned["rls"]["p0"]),
        "ridge": lambda: rolling_ridge(
            x, y, tuned["ridge"]["window"], L, tuned["ridge"]["alpha"]
        ),
        "kalman_jump": lambda: kalman_rj(
            x, y, true_rho, true_snr, true_p_jump, None, L
        ),
        "kalman_robust": lambda: kalman_rj(x, y, L=L, **tuned["kalman_robust"]),
    }
    preds = {"kalman": kalman_ar1(x, y, true_rho, true_snr, L)}
    for n in names:
        if n in makers:
            preds[n] = makers[n]()
    return preds


def run_baselines(n, n_val, T, d, L, n_boot, dry, names=BASELINES, cells="all"):
    start, dev = L + 16, runlog.device_name("cpu")
    cell_list = eval_cells() if cells == "all" else [cell_by_name(c) for c in cells]
    ids, rows = {}, []
    for cell in cell_list:
        t0 = time.time()
        tuned = tune_all(cell, L, n_val, T, d, names)
        x, y, w, clean = make_cell(cell, n, T, d, split="eval")
        cp = cell.params
        preds = baseline_preds(x, y, cp["rho"], cell.snr, cp["p_jump"], L, tuned, names)
        preds["oracle"] = clean
        wall = time.time() - t0
        line = []
        for name in names:
            ids.setdefault(name, runlog.new_run_id(name))
            m = summarize(y, preds[name], clean, preds["kalman"], start, n_boot)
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


def run_recovery(n, n_val, T, d, L, dry, names=BASELINES):
    """Forced jump at step 256 (SNR 0.1). Tuned methods are tuned on jumps-gauss@snr0.1;
    kalman_jump assumes the jump rate of the jump cells (EVAL_P_JUMP)."""
    tuned = tune_all(cell_by_name("jumps-gauss@snr0.1"), L, n_val, T, d, names)
    x, y, w, clean = make_recovery_set(n, T, d)
    preds = baseline_preds(x, y, EVAL_RHO, 0.1, EVAL_P_JUMP, L, tuned, names)
    if list(names) == list(
        BASELINES
    ):  # fixed-lambda RLS references only in the full run
        preds["rls_fast"] = rls(x, y, 0.95, L, 0.25)
        preds["rls_slow"] = rls(x, y, 0.999, L, 0.25)
    for name, p in preds.items():
        if name in ("zero", "oracle"):
            continue
        if name not in names and not name.startswith("rls_"):
            continue  # plain Kalman is computed as a reference but only logged if asked for
        curve = recovery_curve(y, p, clean)
        print(
            f"{name:13s} excess MSE: first 20 steps {curve[:20].mean():.4f} | steps 60-128 {curve[60:].mean():.4f}"
        )
        if not dry:
            runlog.log_curve(
                runlog.new_run_id(name), name, "recovery", np.arange(len(curve)), curve
            )


# ---------- trained neural models ----------


def run_model(ckpt_path, cells="all", n=2000, n_boot=1000, dry=False, device="auto"):
    device = auto_device(device)
    model, ck = load_model(ckpt_path, device)
    cfg = ck["config"]
    L, T, d, start = cfg["L"], cfg["T"], cfg["d"], cfg["L"] + 16
    cell_list = eval_cells() if cells == "all" else [cell_by_name(c) for c in cells]
    rows = []
    for cell in cell_list:
        x, y, w, clean = make_cell(cell, n, T, d, split="eval")
        p = predict(model, x, y, L, device)
        pk = kalman_ar1(x, y, cell.params["rho"], cell.snr, L)
        m = summarize(y, p, clean, pk, start, n_boot)
        info = json.dumps(
            dict(lr=cfg["lr"], batch=cfg["batch"], task=cfg["task"], loss=cfg["loss"])
        )
        rows.append(
            dict(
                run_id=ck["run_id"],
                device=runlog.device_name(device),
                config=cfg["config_path"],
                model=cfg["model"],
                seed=cfg["seed"],
                steps=ck["step"],
                wall_time_s=f"{ck['wall_time']:.0f}",
                cell=cell.name,
                L=L,
                n_seq=n,
                params=info,
                **m,
            )
        )
        print(
            f"{cfg['model']:12s} {cell.name:22s} R2 {100 * m['r2']:7.3f}% | frac_kalman {m['frac_kalman']:.3f} [{m['fk_lo']:.3f}, {m['fk_hi']:.3f}] | collapse {m['collapse']:.2f}",
            flush=True,
        )
    if cells == "all":
        x, y, w, clean = make_recovery_set(n, T, d)
        curve = recovery_curve(y, predict(model, x, y, L, device), clean)
        if not dry:
            runlog.log_curve(
                ck["run_id"], cfg["model"], "recovery", np.arange(len(curve)), curve
            )
    if not dry:
        runlog.log_runs(rows)
        print(f"logged {len(rows)} rows to {runlog.RUNS_CSV}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baselines", "recovery", "model"])
    ap.add_argument("--ckpt", help="checkpoint path (for 'model')")
    ap.add_argument(
        "--cells", default="all", help="'all' or comma-separated cell names"
    )
    ap.add_argument(
        "--only",
        default="all",
        help="baselines/recovery: comma-separated subset of " + ",".join(BASELINES),
    )
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--L", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true", help="small sizes for a smoke test")
    ap.add_argument("--dry-run", action="store_true", help="print only, write nothing")
    a = ap.parse_args()
    if a.quick:
        a.n, a.n_val, a.n_boot = 200, 100, 200
    cells = "all" if a.cells == "all" else a.cells.split(",")
    names = parse_only(a.only)
    if a.what == "baselines":
        run_baselines(a.n, a.n_val, a.T, a.d, a.L, a.n_boot, a.dry_run, names, cells)
    elif a.what == "recovery":
        run_recovery(a.n, a.n_val, a.T, a.d, a.L, a.dry_run, names)
    else:
        run_model(a.ckpt, cells, a.n, a.n_boot, a.dry_run, a.device)


if __name__ == "__main__":
    main()
