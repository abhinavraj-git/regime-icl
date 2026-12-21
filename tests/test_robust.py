import numpy as np
import pytest

from icl_drift.baselines.kalman import kalman_ar1
from icl_drift.baselines.robust import kalman_rj, tune_robust
from icl_drift.data.synthetic import sample


def r2(y, p, s=17):
    return 1 - ((y[:, s:] - p[:, s:]) ** 2).sum() / (y[:, s:] ** 2).sum()


@pytest.mark.parametrize("L", [1, 4])
def test_reduces_to_plain_kalman(L):
    """p_jump = 0 and no Huber must give exactly kalman_ar1, also with per-sequence params."""
    x, y, _, _ = sample(6, 200, 4, snr=0.1, rng=np.random.default_rng(5))
    rho = np.array([0.999, 0.99, 0.9999, 0.999, 0.995, 0.98])
    snr = np.array([0.1, 1.0, 0.01, 0.3, 0.1, 0.03])
    assert np.allclose(
        kalman_rj(x, y, rho, snr, 0.0, None, L), kalman_ar1(x, y, rho, snr, L)
    )


@pytest.mark.parametrize("L", [1, 16])
def test_no_label_leakage(L):
    """Changing labels at or after t-L+1 must not change the prediction at t."""
    x, y, _, _ = sample(
        4, 128, 4, snr=0.1, p_jump=0.01, t_noise=True, rng=np.random.default_rng(3)
    )
    run = lambda yy: kalman_rj(x, yy, 0.999, 0.1, 0.01, 1.5, L)
    t = 80
    y2 = y.copy()
    y2[:, t - L + 1 :] += 100.0
    assert np.allclose(run(y)[:, : t + 1], run(y2)[:, : t + 1])
    assert np.all(run(y)[:, :L] == 0)


@pytest.mark.parametrize("snr", [1.0, 0.1])
def test_jump_aware_beats_plain_kalman_on_jumps(snr):
    x, y, _, clean = sample(
        300, 512, 4, snr=snr, rho=0.999, p_jump=0.005, rng=np.random.default_rng(7)
    )
    k = r2(y, kalman_ar1(x, y, 0.999, snr))
    j = r2(y, kalman_rj(x, y, 0.999, snr, 0.005))
    assert k < j <= r2(y, clean)


def test_huber_beats_plain_kalman_on_fat_tails():
    x, y, _, clean = sample(
        300, 512, 4, snr=1.0, rho=0.999, t_noise=True, rng=np.random.default_rng(7)
    )
    k = r2(y, kalman_ar1(x, y, 0.999, 1.0))
    h = r2(y, kalman_rj(x, y, 0.999, 1.0, 0.0, 1.5))
    assert k < h <= r2(y, clean)


def test_tuning_never_worse_than_start():
    xv, yv, _, _ = sample(
        100,
        256,
        4,
        snr=0.1,
        rho=0.999,
        p_jump=0.005,
        t_noise=True,
        rng=np.random.default_rng(8),
    )
    score = lambda p: r2(yv, p)
    start = dict(rho=0.999, snr=0.1)
    best = tune_robust(xv, yv, 1, score, start)
    assert set(best) == {"rho", "snr", "p_jump", "huber"}
    assert (
        score(kalman_rj(xv, yv, **best))
        >= score(kalman_ar1(xv, yv, 0.999, 0.1)) - 1e-12
    )
