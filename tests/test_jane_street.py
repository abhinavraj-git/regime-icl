"""Jane Street pipeline on a small fake dataset: row counts, lag join, scaling and leakage.

Most tests use the 'corr' feature selector. LightGBM is tested in a separate Python process, because on
macOS LightGBM and torch each bundle libomp and segfault when both load in one pytest process."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from icl_drift.data.jane_street import TARGET, prepare

SPLITS = {"train": (10, 39), "val": (42, 51), "test": (54, 63)}
N_FEAT = 6


def fake(
    seed=0,
    drop=(
        (1, 20),
        (1, 21),
        (2, 30),
        (2, 31),
        (2, 32),
        (2, 33),
        (2, 34),
        (2, 35),
        (2, 36),
    ),
):
    """3 symbols x dates 10..63 x 32 time_ids. Symbol 1 misses 2 days, symbol 2 misses 7 in a row.
    feature_00 drives the target, so LightGBM should rank it first."""
    rng = np.random.default_rng(seed)
    rows = [
        (d, t, s)
        for s in range(3)
        for d in range(10, 64)
        for t in range(32)
        if (s, d) not in drop
    ]
    d, t, s = (np.array(c) for c in zip(*rows))
    n = len(rows)
    feats = {
        f"feature_{i:02d}": rng.standard_normal(n).astype(np.float32)
        for i in range(N_FEAT)
    }
    feats["feature_03"][rng.random(n) < 0.1] = np.nan
    y = np.clip(0.8 * feats["feature_00"] + 0.5 * rng.standard_normal(n), -5, 5).astype(
        np.float32
    )
    return pl.LazyFrame(
        dict(
            date_id=d.astype(np.int16),
            time_id=t.astype(np.int16),
            symbol_id=s.astype(np.int8),
            weight=rng.uniform(0.5, 3, n).astype(np.float32),
            **feats,
            **{TARGET: y},
        )
    )


def run(lf):
    return prepare(lf, SPLITS, n_features=3, first_date=10, stride=8, selector="corr")


@pytest.fixture(scope="module")
def out():
    return run(fake())


def test_row_counts_and_layout(out):
    arrays, meta = out
    # 4 time_ids per day after the stride; train: 30 dates x 3 symbols - 2 - 7 missing symbol-days
    assert meta["rows"]["train"] == 4 * (30 * 3 - 2 - 7)
    assert meta["rows"]["val"] == 4 * 10 * 3 and meta["rows"]["test"] == 4 * 10 * 3
    tr = arrays["train"]
    assert tr["tokens"].shape == (len(tr["y"]), 2 * 3 + 2)
    assert list(tr["symbols"]) == [0, 1, 2] and tr["offsets"][-1] == len(tr["y"])
    assert meta["features"][0] == "feature_00"


def test_scaling_uses_train_only(out):
    arrays, meta = out
    x = arrays["train"]["tokens"][:, :3]
    assert np.all(np.abs(x) <= 5.0) and not np.isnan(x).any()
    assert np.allclose(x.mean(0), 0, atol=0.1) and np.allclose(x.std(0), 1, atol=0.1)
    assert abs(arrays["train"]["y"].std() - 1) < 0.02  # y divided by its train std


def test_lag_is_previous_available_date_same_time():
    arrays, meta = run(fake())
    a = arrays["train"]
    # symbol 1, date 22, time 8: previous available date is 19 (20, 21 missing) -> gap 3 <= MAX_GAP
    lf = fake().collect()
    prev = lf.filter(
        (pl.col("symbol_id") == 1)
        & (pl.col("date_id") == 19)
        & (pl.col("time_id") == 8)
    )
    i = np.nonzero(
        (a["date"] == 22)
        & (a["time"] == 8)
        & (np.arange(len(a["y"])) >= a["offsets"][1])
        & (np.arange(len(a["y"])) < a["offsets"][2])
    )[0]
    assert len(i) == 1
    assert a["tokens"][i[0], -1] == 1.0
    assert np.isclose(
        a["tokens"][i[0], -2], prev[TARGET][0] / meta["scaler"]["y_std"], atol=1e-5
    )


def test_old_label_is_dropped():
    arrays, _ = run(fake())
    a = arrays["train"]
    s0, s1 = a["offsets"][2], a["offsets"][3]
    i = (
        np.nonzero(a["date"][s0:s1] == 37)[0] + s0
    )  # previous available date 29 -> gap 8 > MAX_GAP
    assert (
        len(i) == 4
        and np.all(a["tokens"][i, -1] == 0)
        and np.all(a["tokens"][i, 3:] == 0)
    )


def test_no_label_leakage():
    """Changing every label on or after date D must not change any token on dates <= D."""
    D = 45
    base = fake()
    changed = base.with_columns(
        pl.when(pl.col("date_id") >= D)
        .then(pl.col(TARGET) + 3.0)
        .otherwise(pl.col(TARGET))
        .alias(TARGET)
    )
    a, _ = run(base)
    b, _ = run(changed)
    for split in (
        "train",
        "val",
    ):  # feature selection / scaling see train labels only (dates < 42)
        ta, tb = a[split], b[split]
        keep = ta["date"] <= D
        assert np.array_equal(ta["tokens"][keep], tb["tokens"][keep]), split
    # and the change does show up the next day: labels are used, one day late
    tv_a, tv_b = a["val"], b["val"]
    nxt = tv_a["date"] == D + 1
    assert not np.array_equal(tv_a["tokens"][nxt], tv_b["tokens"][nxt])


def test_save_load_roundtrip(out, tmp_path):
    from icl_drift.data.jane_street import load, save

    arrays, meta = out
    save(arrays, meta, tmp_path / "js.npz")
    a2, m2 = load(tmp_path / "js.npz")
    assert m2["features"] == meta["features"]
    for s in arrays:
        for k in arrays[s]:
            assert np.array_equal(arrays[s][k], a2[s][k])


def test_lightgbm_selection_in_subprocess():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from test_jane_street import fake, SPLITS;"
        "from icl_drift.data.jane_street import prepare;"
        "_, m = prepare(fake(), SPLITS, n_features=3, first_date=10, stride=8, lgb_rows=50_000);"
        "assert m['features'][0] == 'feature_00', m['features']; print('ok')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).parent)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
