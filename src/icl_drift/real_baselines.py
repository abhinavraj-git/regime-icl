"""Classical baselines on the prepared Jane Street data. Scored with the competition metric (weighted R²).

zero           predict 0
ridge          static ridge on all 34 token columns, fitted on train, alpha chosen on val
lightgbm       gradient-boosted trees on the same 34 columns, early-stopped on val
rls            online recursive least squares per symbol on the (x_lag, y_lag) pairs, forgetting lam
kalman_rw      online random-walk Kalman filter per symbol on the same pairs (drift q, noise r)

The online methods run through train -> val -> test in date order per symbol, so their state carries over,
but each row only uses pairs whose label arrived on an earlier date (the lag join guarantees it).
Hyperparameters are picked on val; test is scored once.

python -m icl_drift.real_baselines --data /kaggle/input/.../js_prepared.npz
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from icl_drift import runlog
from icl_drift.data.jane_street import load
from icl_drift.metrics import weighted_r2

SPLITS = ("train", "val", "test")
RLS_GRID = dict(lam=[0.999, 0.9999, 0.99999, 1.0], p0=[0.01, 0.1])
KF_GRID = dict(q=[1e-8, 1e-7, 1e-6, 1e-5], p0=[0.01, 0.1])
RIDGE_ALPHAS = [1.0, 1e2, 1e4, 1e6]


# ---------- per-symbol series ----------


def to_series(arrays: dict) -> dict:
    """Concatenate train, val, test per symbol (date order) and pad to (S, Tmax)."""
    per_sym: dict[int, list] = {}
    for code, split in enumerate(SPLITS):
        a = arrays[split]
        for i, sym in enumerate(a["symbols"]):
            lo, hi = a["offsets"][i], a["offsets"][i + 1]
            part = dict(
                tokens=a["tokens"][lo:hi],
                y=a["y"][lo:hi],
                weight=a["weight"][lo:hi],
                date=a["date"][lo:hi],
                split=np.full(hi - lo, code, np.int8),
            )
            per_sym.setdefault(int(sym), []).append(part)
    syms = sorted(per_sym)
    cat = {
        s: {k: np.concatenate([p[k] for p in per_sym[s]]) for k in per_sym[s][0]}
        for s in syms
    }
    S, T = len(syms), max(len(cat[s]["y"]) for s in syms)
    D = cat[syms[0]]["tokens"].shape[1]
    out = dict(
        symbols=np.array(syms),
        tokens=np.zeros((S, T, D), np.float32),
        y=np.zeros((S, T), np.float32),
        weight=np.zeros((S, T), np.float32),
        date=np.full((S, T), -1, np.int32),
        split=np.full((S, T), -1, np.int8),
        valid=np.zeros((S, T), bool),
    )
    for i, s in enumerate(syms):
        n = len(cat[s]["y"])
        for k in ("tokens", "y", "weight", "date", "split"):
            out[k][i, :n] = cat[s][k]
        out["valid"][i, :n] = True
    return out


def online_filter(tokens, valid, lam=1.0, q=0.0, p0=0.1, r=1.0):
    """Online linear filter per symbol, vectorised over symbols.

    Each step: P <- P / lam + q I (forgetting / random-walk drift), then update with the pair
    (x_lag, y_lag) if its label exists, then predict y_t = x_t . m.  lam < 1, q = 0 is RLS;
    lam = 1, q > 0 is a random-walk Kalman filter. Only pairs in the current token are used."""
    S, T, D = tokens.shape
    d = (D - 2) // 2
    m = np.zeros((S, d))
    P = np.broadcast_to(np.eye(d) * p0, (S, d, d)).copy()
    Qi = q * np.eye(d)
    pred = np.zeros((S, T))
    for t in range(T):
        tok = tokens[:, t].astype(np.float64)
        xq, xo, yo = tok[:, :d], tok[:, d : 2 * d], tok[:, 2 * d]
        has = (tok[:, 2 * d + 1] > 0) & valid[:, t]
        P = P / lam + Qi
        if has.any():
            Px = np.einsum("nij,nj->ni", P, xo)
            K = Px / ((xo * Px).sum(-1) + r)[:, None]
            K[~has] = 0.0
            m = m + K * (yo - (xo * m).sum(-1))[:, None]
            P = P - K[:, :, None] * Px[:, None, :]
            P = 0.5 * (P + P.transpose(0, 2, 1))
        pred[:, t] = (xq * m).sum(-1)
    return pred


# ---------- metrics ----------


def scores(ser, pred, split_code, n_boot=1000, seed=0):
    """Weighted R² on one split + 95% CI from a bootstrap over dates (whole days resampled)."""
    msk = ser["valid"] & (ser["split"] == split_code)
    y, p, w, dates = ser["y"][msk], pred[msk], ser["weight"][msk], ser["date"][msk]
    r2 = weighted_r2(y, p, w)
    uniq, inv = np.unique(dates, return_inverse=True)
    sse = np.bincount(inv, w * (y - p) ** 2)
    sst = np.bincount(inv, w * y**2)
    lo = hi = float("nan")
    if n_boot > 0:
        idx = np.random.default_rng(seed).integers(0, len(uniq), (n_boot, len(uniq)))
        boot = 1 - sse[idx].sum(1) / sst[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
    daily = 1 - sse / sst
    return dict(
        r2=r2,
        r2_lo=lo,
        r2_hi=hi,
        daily_mean=float(daily.mean()),
        daily_pos=float((daily > 0).mean()),
        collapse=float(p.std() / y.std()),
        n=int(msk.sum()),
    )


# ---------- static models ----------


def _flat(ser, code):
    msk = ser["valid"] & (ser["split"] == code)
    return msk, ser["tokens"][msk].astype(np.float64), ser["y"][msk], ser["weight"][msk]


def fit_ridge(ser):
    _, X, y, w = _flat(ser, 0)
    vmsk, Xv, yv, wv = _flat(ser, 1)
    XtW = X.T * w
    best = None
    for a in RIDGE_ALPHAS:
        beta = np.linalg.solve(XtW @ X + a * np.eye(X.shape[1]), XtW @ y)
        s = weighted_r2(yv, Xv @ beta, wv)
        if best is None or s > best[0]:
            best = (s, a, beta)
    _, a, beta = best
    pred = np.zeros(ser["y"].shape)
    pred[ser["valid"]] = ser["tokens"][ser["valid"]].astype(np.float64) @ beta
    return pred, dict(alpha=a)


def fit_lightgbm(ser, max_rows=2_000_000, seed=0):
    import lightgbm as lgb

    _, X, y, w = _flat(ser, 0)
    _, Xv, yv, wv = _flat(ser, 1)
    if len(y) > max_rows:
        i = np.random.default_rng(seed).choice(len(y), max_rows, replace=False)
        X, y, w = X[i], y[i], w[i]
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=500,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        X.astype(np.float32),
        y,
        sample_weight=w,
        eval_set=[(Xv.astype(np.float32), yv)],
        eval_sample_weight=[wv],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    pred = np.zeros(ser["y"].shape)
    pred[ser["valid"]] = model.predict(ser["tokens"][ser["valid"]])
    return pred, dict(n_trees=int(model.best_iteration_ or model.n_estimators))


# ---------- driver ----------


def tune_online(ser, grid, kind, log=print):
    """Run every config over the whole series once; pick by val R²; keep its predictions."""
    best = None
    for vals in itertools.product(*grid.values()):
        hp = dict(zip(grid, vals))
        t0 = time.time()
        pred = online_filter(ser["tokens"], ser["valid"], **hp)
        s = scores(ser, pred, 1, n_boot=0)["r2"]
        log(f"  {kind:10s} {hp}  val R² {100 * s:7.3f}%  ({time.time() - t0:.0f}s)")
        if best is None or s > best[0]:
            best = (s, hp, pred)
    return best[2], best[1]


def run(path, out_dir: Path, methods, dry=False, n_boot=1000):
    t0 = time.time()
    arrays, meta = load(path)
    ser = to_series(arrays)
    print(
        f"series: {ser['tokens'].shape} (symbols, steps, token dim) | loaded in {time.time() - t0:.0f}s"
    )

    preds, params = {"zero": np.zeros(ser["y"].shape)}, {"zero": {}}
    if "ridge" in methods:
        preds["ridge"], params["ridge"] = fit_ridge(ser)
    if "rls" in methods:
        preds["rls"], params["rls"] = tune_online(ser, RLS_GRID, "rls")
    if "kalman_rw" in methods:
        preds["kalman_rw"], params["kalman_rw"] = tune_online(ser, KF_GRID, "kalman_rw")
    if "lightgbm" in methods:
        t1 = time.time()
        preds["lightgbm"], params["lightgbm"] = fit_lightgbm(ser)
        print(f"  lightgbm {params['lightgbm']} ({time.time() - t1:.0f}s)")

    rows, dev = [], runlog.device_name("cpu")
    print(
        f"\n{'method':10s} {'split':5s} {'wR² %':>8s} {'95% CI (days)':>20s} {'daily mean %':>13s} "
        f"{'days > 0':>9s} {'pred/y std':>10s}"
    )
    for name, pred in preds.items():
        rid = runlog.new_run_id(name)
        for code, split in ((1, "val"), (2, "test")):
            sc = scores(ser, pred, code, n_boot)
            print(
                f"{name:10s} {split:5s} {100 * sc['r2']:8.3f} [{100 * sc['r2_lo']:7.3f}, {100 * sc['r2_hi']:7.3f}] "
                f"{100 * sc['daily_mean']:13.3f} {sc['daily_pos']:9.2f} {sc['collapse']:10.3f}"
            )
            rows.append(
                dict(
                    run_id=rid,
                    device=dev,
                    config="real_baselines",
                    model=name,
                    seed=0,
                    steps=0,
                    wall_time_s=f"{time.time() - t0:.0f}",
                    cell=f"real-{split}",
                    L=1,
                    n_seq=sc["n"],
                    r2=sc["r2"],
                    r2_lo=sc["r2_lo"],
                    r2_hi=sc["r2_hi"],
                    collapse=sc["collapse"],
                    params=json.dumps(
                        dict(
                            params[name],
                            daily_mean=sc["daily_mean"],
                            daily_pos=sc["daily_pos"],
                            features=len(meta["features"]),
                        )
                    ),
                )
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "real_baseline_preds.npz",
        symbols=ser["symbols"],
        date=ser["date"],
        split=ser["split"],
        valid=ser["valid"],
        **{k: v.astype(np.float32) for k, v in preds.items()},
    )
    if not dry:
        runlog.log_runs(rows)
        print(f"logged {len(rows)} rows to {runlog.RUNS_CSV}")
    print(f"done in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to js_prepared.npz")
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    ap.add_argument("--methods", default="ridge,rls,kalman_rw,lightgbm")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run(a.data, a.out, a.methods.split(","), a.dry_run, a.n_boot)


if __name__ == "__main__":
    main()
