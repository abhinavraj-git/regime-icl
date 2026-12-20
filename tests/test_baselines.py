import numpy as np
import pytest

from icl_drift.baselines.kalman import kalman_ar1
from icl_drift.baselines.rls import rls, rolling_ridge, tune_rls
from icl_drift.data.synthetic import sample


def r2(y, p, s=17):
    return 1 - ((y[:, s:] - p[:, s:]) ** 2).sum() / (y[:, s:] ** 2).sum()


@pytest.mark.parametrize("snr", [1.0, 0.1, 0.01])
def test_kalman_below_oracle_and_above_rls(snr):
    # tune RLS on one sample, score everything on a different one (no tuning luck)
    xv, yv, _, _ = sample(300, 512, 4, snr=snr, rho=0.999, rng=np.random.default_rng(8))
    best = tune_rls(xv, yv, 1, lambda p: r2(yv, p))
    x, y, w, clean = sample(
        300, 512, 4, snr=snr, rho=0.999, rng=np.random.default_rng(7)
    )
    k = r2(y, kalman_ar1(x, y, 0.999, snr))
    assert k <= r2(y, clean)  # never beats the oracle
    assert (
        k >= r2(y, rls(x, y, best["lam"], 1, best["p0"])) - 5e-4
    )  # at least ties tuned RLS


@pytest.mark.parametrize("L", [1, 16])
@pytest.mark.parametrize("method", ["kalman", "rls", "ridge"])
def test_no_label_leakage(method, L):
    """Changing labels at or after t-L+1 must not change the prediction at t."""
    x, y, _, _ = sample(4, 128, 4, snr=0.1, rng=np.random.default_rng(3))
    run = {
        "kalman": lambda yy: kalman_ar1(x, yy, 0.999, 0.1, L),
        "rls": lambda yy: rls(x, yy, 0.99, L),
        "ridge": lambda yy: rolling_ridge(x, yy, 32, L),
    }[method]
    t = 80
    y2 = y.copy()
    y2[:, t - L + 1 :] += 100.0  # corrupt every label not yet visible at time t
    assert np.allclose(run(y)[:, : t + 1], run(y2)[:, : t + 1])
    assert np.all(run(y)[:, :L] == 0)  # nothing visible yet -> predict 0


def test_rolling_ridge_matches_brute_force():
    x, y, _, _ = sample(2, 60, 3, rng=np.random.default_rng(4))
    W, L, a, t = 10, 2, 5.0, 40
    xs, ys = x[0, t - L - W + 1 : t - L + 1], y[0, t - L - W + 1 : t - L + 1]
    w = np.linalg.solve(xs.T @ xs + a * np.eye(3), xs.T @ ys)
    assert np.isclose(rolling_ridge(x, y, W, L, a)[0, t], x[0, t] @ w)
