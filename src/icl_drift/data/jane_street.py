"""Jane Street real-market data -> per-symbol token arrays, with no label leakage.

Pipeline (each step uses training dates only where it learns anything):
  1. filter   date_id >= 677 (every day has all 968 time_ids) and every 8th time_id -> 121 rows/day
  2. lag join same symbol, same time_id, previous AVAILABLE date: x_lag, y_lag (labels arrive one day
              late, as in the competition). lag_gap = days back; the label is used only if gap <= MAX_GAP.
  3. splits   by date with 2-day gaps: train 677-1398 | val 1401-1548 | test 1551-1698
  4. features top 16 by LightGBM gain, fitted on a sample of TRAIN rows
  5. scale    standardise x with train mean/std, NaN -> 0, clip to +-5; y divided by its train std
  6. arrays   token = [x_t, x_lag, y_lag, has_label]  (same layout as tokens.make_tokens), per symbol

python -m icl_drift.data.jane_street --out /kaggle/working/js_prepared.npz          # full run (Kaggle CPU)
python -m icl_drift.data.jane_street --out /tmp/js_small.npz --max-date 760         # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

DATA = "/kaggle/input/competitions/jane-street-real-time-market-data-forecasting"
FIRST_DATE = 677
TIME_STRIDE = 8
SPLITS = {"train": (677, 1398), "val": (1401, 1548), "test": (1551, 1698)}
TARGET = "responder_6"
N_FEATURES = 16
CLIP = 5.0
MAX_GAP = 5  # a "previous day" label older than this many dates is treated as missing


def scan(data: str = DATA) -> pl.LazyFrame:
    return pl.scan_parquet(f"{data}/train.parquet/*/*.parquet")


def feature_columns(lf: pl.LazyFrame) -> list[str]:
    return [c for c in lf.collect_schema().names() if c.startswith("feature_")]


def filter_rows(
    lf: pl.LazyFrame, first_date=FIRST_DATE, stride=TIME_STRIDE, max_date=None
):
    out = lf.filter(
        (pl.col("date_id") >= first_date) & (pl.col("time_id") % stride == 0)
    )
    if max_date is not None:
        out = out.filter(pl.col("date_id") <= max_date)
    return out


def add_lags(lf: pl.LazyFrame, feats: list[str], max_gap=MAX_GAP) -> pl.LazyFrame:
    """Previous available date for the same (symbol, time_id). Reads only strictly earlier dates."""
    key = ["symbol_id", "time_id"]
    lf = lf.sort(["symbol_id", "time_id", "date_id"])
    gap = (pl.col("date_id") - pl.col("date_id").shift(1).over(key)).alias("lag_gap")
    lagged = [pl.col(c).shift(1).over(key).alias(f"{c}_lag") for c in feats + [TARGET]]
    lf = lf.with_columns(gap, *lagged)
    too_old = pl.col("lag_gap").is_null() | (pl.col("lag_gap") > max_gap)
    return lf.with_columns(
        pl.when(too_old)
        .then(None)
        .otherwise(pl.col(f"{TARGET}_lag"))
        .alias(f"{TARGET}_lag")
    ).sort(["symbol_id", "date_id", "time_id"])


def add_split(lf: pl.LazyFrame, splits=SPLITS) -> pl.LazyFrame:
    expr = pl.lit(None, dtype=pl.String)
    for name, (lo, hi) in reversed(list(splits.items())):
        expr = (
            pl.when(pl.col("date_id").is_between(lo, hi))
            .then(pl.lit(name))
            .otherwise(expr)
        )
    return lf.with_columns(expr.alias("split")).filter(pl.col("split").is_not_null())


def select_features(
    train: pl.DataFrame, feats: list[str], n=N_FEATURES, max_rows=1_000_000, seed=0
):
    """Top-n features by LightGBM gain on (a sample of) training rows only."""
    import lightgbm as lgb

    if train.height > max_rows:
        train = train.sample(max_rows, seed=seed)
    X = train.select(feats).to_numpy().astype(np.float32)
    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=200,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X, train[TARGET].to_numpy(), sample_weight=train["weight"].to_numpy())
    gain = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(-gain)[:n]
    return [feats[i] for i in order], {feats[i]: float(gain[i]) for i in order}


def select_features_corr(train: pl.DataFrame, feats: list[str], n=N_FEATURES):
    """Fallback ranking by |weighted correlation| with the target. Used by the fast unit tests: on macOS,
    LightGBM and torch each ship libomp and crash if both load in one process (Kaggle/Linux is fine)."""
    w = train["weight"].to_numpy().astype(np.float64)
    y = train[TARGET].to_numpy().astype(np.float64)
    X = np.nan_to_num(train.select(feats).to_numpy().astype(np.float64))
    Xc, yc = X - np.average(X, 0, w), y - np.average(y, weights=w)
    cov = (w[:, None] * Xc * yc[:, None]).sum(0)
    corr = np.abs(cov) / np.sqrt(
        (w[:, None] * Xc**2).sum(0) * (w * yc**2).sum() + 1e-12
    )
    order = np.argsort(-corr)[:n]
    return [feats[i] for i in order], {feats[i]: float(corr[i]) for i in order}


def fit_scaler(train: pl.DataFrame, sel: list[str]) -> dict:
    mean = train.select(pl.col(sel).fill_nan(None).mean()).row(0)
    std = train.select(pl.col(sel).fill_nan(None).std()).row(0)
    std = [s if s and s > 1e-8 else 1.0 for s in std]
    y_std = float(train[TARGET].std())
    return dict(mean=dict(zip(sel, mean)), std=dict(zip(sel, std)), y_std=y_std)


def _scaled(df: pl.DataFrame, cols: list[str], sc: dict, suffix="") -> np.ndarray:
    out = df.select(
        ((pl.col(f"{c}{suffix}").fill_nan(None) - sc["mean"][c]) / sc["std"][c])
        .fill_null(0.0)
        .clip(-CLIP, CLIP)
        for c in cols
    )
    return out.to_numpy().astype(np.float32)


def build_arrays(df: pl.DataFrame, sel: list[str], sc: dict) -> dict[str, np.ndarray]:
    """One split -> concatenated per-symbol arrays + offsets. Rows are sorted by symbol, date, time."""
    df = df.sort(["symbol_id", "date_id", "time_id"])
    x, xl = _scaled(df, sel, sc), _scaled(df, sel, sc, "_lag")
    yl_raw = df[f"{TARGET}_lag"].to_numpy()
    has = ~np.isnan(yl_raw.astype(np.float64))
    yl = np.where(has, yl_raw / sc["y_std"], 0.0).astype(np.float32)
    xl[~has] = 0.0  # a lag row without a usable label carries nothing
    tok = np.concatenate([x, xl, yl[:, None], has[:, None].astype(np.float32)], axis=1)
    sym = df["symbol_id"].to_numpy()
    symbols, starts = np.unique(sym, return_index=True)
    offsets = np.append(starts, len(sym)).astype(np.int64)
    return dict(
        tokens=tok,
        y=(df[TARGET].to_numpy() / sc["y_std"]).astype(np.float32),
        weight=df["weight"].to_numpy().astype(np.float32),
        date=df["date_id"].to_numpy().astype(np.int16),
        time=df["time_id"].to_numpy().astype(np.int16),
        symbols=symbols.astype(np.int16),
        offsets=offsets,
    )


def prepare(
    lf: pl.LazyFrame,
    splits=SPLITS,
    n_features=N_FEATURES,
    max_date=None,
    first_date=FIRST_DATE,
    stride=TIME_STRIDE,
    lgb_rows=1_000_000,
    selector="lgbm",
):
    """Returns (arrays: {split: {name: array}}, meta: dict). selector: 'lgbm' (real runs) or 'corr'."""
    feats = feature_columns(lf)
    base = filter_rows(lf, first_date, stride, max_date).select(
        ["date_id", "time_id", "symbol_id", "weight", TARGET] + feats
    )
    df = add_split(add_lags(base, feats), splits).collect()

    train = df.filter(pl.col("split") == "train")
    if selector == "lgbm":
        sel, gains = select_features(train, feats, n_features, lgb_rows)
    else:
        sel, gains = select_features_corr(train, feats, n_features)
    sc = fit_scaler(train, sel)

    arrays = {
        name: build_arrays(df.filter(pl.col("split") == name), sel, sc)
        for name in splits
    }
    meta = dict(
        features=sel,
        gain=gains,
        selector=selector,
        scaler=sc,
        splits=splits,
        target=TARGET,
        first_date=first_date,
        time_stride=stride,
        max_gap=MAX_GAP,
        clip=CLIP,
        token_layout="[x_t (d), x_lag (d), y_lag, has_label]",
        rows={k: int(len(v["y"])) for k, v in arrays.items()},
        label_coverage={k: float(v["tokens"][:, -1].mean()) for k, v in arrays.items()},
    )
    return arrays, meta


def save(arrays: dict, meta: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"{s}/{k}": v for s, d in arrays.items() for k, v in d.items()}
    np.savez(out, **flat)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load(path: str | Path) -> tuple[dict, dict]:
    path = Path(path)
    z = np.load(path)
    arrays: dict = {}
    for key in z.files:
        s, k = key.split("/")
        arrays.setdefault(s, {})[k] = z[key]
    return arrays, json.loads(path.with_suffix(".json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/js_prepared.npz"))
    ap.add_argument(
        "--max-date", type=int, default=None, help="smoke run: stop at this date_id"
    )
    ap.add_argument("--lgb-rows", type=int, default=1_000_000)
    a = ap.parse_args()

    t0 = time.time()
    splits = SPLITS
    if (
        a.max_date is not None
    ):  # smoke run: shrink the splits to fit, keeping 2-day gaps
        span = (a.max_date - FIRST_DATE) // 3
        splits = {
            "train": (FIRST_DATE, FIRST_DATE + span - 3),
            "val": (FIRST_DATE + span, FIRST_DATE + 2 * span - 3),
            "test": (FIRST_DATE + 2 * span, a.max_date),
        }
    arrays, meta = prepare(
        scan(a.data), splits, max_date=a.max_date, lgb_rows=a.lgb_rows
    )
    save(arrays, meta, a.out)
    print(
        json.dumps(
            {k: meta[k] for k in ("features", "rows", "label_coverage")}, indent=1
        )
    )
    print(
        f"y_std (train) {meta['scaler']['y_std']:.4f} | saved {a.out} ({a.out.stat().st_size / 1e6:.0f} MB) "
        f"in {time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()
