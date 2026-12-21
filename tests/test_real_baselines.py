"""Real-data baselines on a small fake prepared dataset: series layout, online filter, leakage, scores."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_jane_street import SPLITS, fake  # noqa: E402

from icl_drift.baselines.rls import rls  # noqa: E402
from icl_drift.data.jane_street import prepare  # noqa: E402
from icl_drift.real_baselines import fit_ridge, online_filter, scores, to_series  # noqa: E402


@pytest.fixture(scope="module")
def ser():
    arrays, _ = prepare(
        fake(), SPLITS, n_features=3, first_date=10, stride=8, selector="corr"
    )
    return to_series(arrays)


def test_series_layout(ser):
    S, T, D = ser["tokens"].shape
    assert S == 3 and D == 2 * 3 + 2
    for i in range(S):
        d = ser["date"][i][ser["valid"][i]]
        assert np.all(np.diff(d) >= 0)  # date order within each symbol
        sp = ser["split"][i][ser["valid"][i]]
        assert np.all(np.diff(sp) >= 0)  # train -> val -> test


def test_online_filter_matches_rls_on_clean_pairs():
    """With every pair present and q = 0 the filter is plain RLS with a one-step label delay."""
    rng = np.random.default_rng(0)
    T, d = 200, 3
    x = rng.standard_normal((2, T, d))
    y = (x @ np.array([0.5, -0.3, 0.2])) + 0.5 * rng.standard_normal((2, T))
    tok = np.zeros((2, T, 2 * d + 2))
    tok[:, :, :d] = x
    tok[:, 1:, d : 2 * d], tok[:, 1:, 2 * d], tok[:, 1:, -1] = x[:, :-1], y[:, :-1], 1.0
    # step 0 has no label but still applies P /= lam, so start at 0.25 * lam to line up with rls()
    p = online_filter(tok, np.ones((2, T), bool), lam=0.99, q=0.0, p0=0.25 * 0.99)
    assert np.allclose(p, rls(x, y, 0.99, 1, 0.25))


def test_online_filter_no_leakage(ser):
    """Changing the target y (not the lagged labels in tokens) must not change any prediction."""
    p1 = online_filter(ser["tokens"], ser["valid"], lam=0.999, p0=0.1)
    ser2 = dict(ser, y=ser["y"] + 5.0)
    p2 = online_filter(ser2["tokens"], ser2["valid"], lam=0.999, p0=0.1)
    assert np.array_equal(p1, p2)


def test_scores_and_ridge(ser):
    s0 = scores(ser, np.zeros(ser["y"].shape), 2, n_boot=200)
    assert s0["r2"] == pytest.approx(0.0, abs=1e-6) and s0["n"] > 0
    pred, hp = fit_ridge(ser)
    s = scores(ser, pred, 2, n_boot=200)
    assert (
        s["r2"] > 0.3 and s["r2_lo"] <= s["r2"] <= s["r2_hi"]
    )  # feature_00 drives y in the fake data
