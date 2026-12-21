"""Planted-signal test: a known drifting signal on REAL Jane Street features.

x  = real standardised features (the top-d by LightGBM gain), windows of T rows from one symbol
y  = the synthetic generator's target built on those x: AR(1) drift, jumps, Gaussian or t noise, chosen SNR
So the right answer is known (oracle, Kalman with true parameters) while the inputs are real: correlated,
fat-tailed, clipped, with intraday structure. If the synthetic-trained models keep their fraction of
Kalman here, a weak result on the real target means "little signal", not "broken model".

Same 16 cells as the synthetic grid. Windows come from the TEST split (eval) and VAL split (tuning).

python -m icl_drift.planted --data .../js_prepared.npz --ckpts "/kaggle/input/**/synth_main-*/final.pt"
"""

from __future__ import annotations

import argparse
import glob
import json
import time

import numpy as np

from icl_drift import runlog
from icl_drift.baselines.kalman import kalman_ar1, tune_kalman
from icl_drift.baselines.rls import rls, tune_rls
from icl_drift.baselines.robust import kalman_rj, tune_robust
from icl_drift.data.jane_street import load
from icl_drift.data.synthetic import eval_cells, sample
from icl_drift.metrics import r2, summarize

PLANT_SEED = 3  # different from the synthetic eval (0), val (1) and recovery (2) seeds


def real_windows(arrays, split, d=4, T=512, n=2000, seed=0):
    """Non-overlapping windows of T consecutive rows of one symbol; first d feature columns
    (features are stored in LightGBM-gain order). Returns (min(n, available), T, d) float64."""
    a = arrays[split]
    wins = []
    for i in range(len(a["symbols"])):
        lo, hi = a["offsets"][i], a["offsets"][i + 1]
        for s in range(lo, hi - T + 1, T):
            wins.append(a["tokens"][s : s + T, :d])
    if not wins:
        raise ValueError(f"no {split} window of length {T}")
    wins = np.stack(wins).astype(np.float64)
    idx = np.random.default_rng(seed).permutation(len(wins))[:n]
    return wins[idx]


def planted_cell(cell, x, seed):
    rng = np.random.default_rng([PLANT_SEED, seed, eval_cells().index(cell)])
    B, T, d = x.shape
    return sample(B, T, d, rng=rng, x=x, **cell.params)


def baselines(cell, xv, x, L=1):
    """Tune on val windows, score on test windows. Returns predictions and tuned params."""
    _, yv, _, _ = planted_cell(cell, xv, seed=1)
    s = L + 16
    score = lambda p: r2(yv[:, s:], p[:, s:])
    kt = tune_kalman(xv, yv, L, score)
    tuned = dict(
        kalman_tuned=kt,
        rls=tune_rls(xv, yv, L, score),
        kalman_robust=tune_robust(xv, yv, L, score, kt),
    )
    x, y, w, clean = planted_cell(cell, x, seed=0)
    p = cell.params
    preds = dict(
        zero=np.zeros_like(y),
        kalman=kalman_ar1(x, y, p["rho"], cell.snr, L),
        kalman_tuned=kalman_ar1(x, y, kt["rho"], kt["snr"], L),
        rls=rls(x, y, tuned["rls"]["lam"], L, tuned["rls"]["p0"]),
        kalman_jump=kalman_rj(x, y, p["rho"], cell.snr, p["p_jump"], None, L),
        kalman_robust=kalman_rj(x, y, L=L, **tuned["kalman_robust"]),
        oracle=clean,
    )
    return (x, y, clean), preds, tuned


def run(
    data,
    ckpts,
    n=2000,
    n_val=500,
    T=512,
    d=4,
    n_boot=1000,
    device="auto",
    dry=False,
    cells="all",
):
    t0 = time.time()
    arrays, meta = load(data)
    x_test = real_windows(arrays, "test", d, T, n, seed=0)
    x_val = real_windows(arrays, "val", d, T, n_val, seed=1)
    feats = meta["features"][:d]
    print(f"real windows: test {x_test.shape}, val {x_val.shape} | features {feats}")

    models = []
    if ckpts:
        from icl_drift.evaluate import auto_device, load_model

        device = auto_device(device)
        for path in sorted(ckpts):
            model, ck = load_model(path, device)
            if ck["config"]["d"] != d:
                print(f"skip {path}: trained with d={ck['config']['d']}")
                continue
            models.append((model, ck))
        print(f"{len(models)} checkpoints on {device}")

    cell_list = (
        eval_cells() if cells == "all" else [c for c in eval_cells() if c.name in cells]
    )
    rows, ids = [], {}
    for cell in cell_list:
        t1 = time.time()
        (x, y, clean), preds, tuned = baselines(cell, x_val, x_test)
        start = 1 + 16
        line = []
        for name, p in preds.items():
            m = summarize(y, p, clean, preds["kalman"], start, n_boot)
            ids.setdefault(name, runlog.new_run_id(name))
            rows.append(
                dict(
                    run_id=ids[name],
                    device=runlog.device_name("cpu"),
                    config="planted",
                    model=name,
                    seed=0,
                    steps=0,
                    wall_time_s=f"{time.time() - t1:.1f}",
                    cell=f"planted-{cell.name}",
                    L=1,
                    n_seq=len(y),
                    params=json.dumps(dict(tuned.get(name, {}), features=feats)),
                    **m,
                )
            )
            if name in ("kalman_tuned", "kalman_robust", "oracle"):
                line.append(f"{name}={100 * m['r2']:.3f}%")
        for model, ck in models:
            from icl_drift.evaluate import predict

            cfg = ck["config"]
            p = predict(model, x, y, cfg["L"], device)
            m = summarize(y, p, clean, preds["kalman"], start, n_boot)
            rows.append(
                dict(
                    run_id=ck["run_id"],
                    device=runlog.device_name(device),
                    config="planted",
                    model=cfg["model"],
                    seed=cfg["seed"],
                    steps=ck["step"],
                    wall_time_s="0",
                    cell=f"planted-{cell.name}",
                    L=cfg["L"],
                    n_seq=len(y),
                    params=json.dumps(
                        dict(features=feats, trained_on=cfg["config_path"])
                    ),
                    **m,
                )
            )
            line.append(f"{cfg['model']}-s{cfg['seed']}={m['frac_kalman']:.2f}")
        print(
            f"{cell.name:22s} " + " ".join(line) + f"  ({time.time() - t1:.0f}s)",
            flush=True,
        )
    if not dry:
        runlog.log_runs(rows)
        print(f"logged {len(rows)} rows to {runlog.RUNS_CSV}")
    print(f"done in {time.time() - t0:.0f}s")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="js_prepared.npz")
    ap.add_argument(
        "--ckpts",
        default="",
        help="glob for synthetic checkpoints (final.pt); empty = baselines only",
    )
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--cells", default="all")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ckpts = glob.glob(a.ckpts, recursive=True) if a.ckpts else []
    cells = "all" if a.cells == "all" else a.cells.split(",")
    run(
        a.data,
        ckpts,
        a.n,
        a.n_val,
        a.T,
        n_boot=a.n_boot,
        device=a.device,
        dry=a.dry_run,
        cells=cells,
    )


if __name__ == "__main__":
    main()
