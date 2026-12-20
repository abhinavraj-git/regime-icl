import numpy as np
import pytest

from icl_drift.data.synthetic import EVAL_RHO, eval_cells, make_cell, sample


@pytest.mark.parametrize("snr", [1.0, 0.1, 0.01])
def test_snr_variance_and_oracle_r2(snr):
    x, y, w, clean = sample(2000, 512, 4, snr=snr, rng=np.random.default_rng(42))
    noise = y - clean
    measured = clean.var() / noise.var()
    assert abs(measured / snr - 1) < 0.05  # empirical SNR within 5%
    assert abs(y.var() - 1) < 0.03  # target scaled to Var(y) ~ 1
    oracle_r2 = 1 - (noise**2).sum() / (y**2).sum()
    assert (
        abs(oracle_r2 / (snr / (1 + snr)) - 1) < 0.10
    )  # R^2 ~ 0.01 at low SNR is noisy; 10% is honest


def test_shapes():
    x, y, w, clean = sample(8, 64, 4, rng=np.random.default_rng(0))
    assert x.shape == (8, 64, 4) and w.shape == (8, 64, 4)
    assert y.shape == (8, 64) and clean.shape == (8, 64)


def test_fat_tails_keep_unit_variance():
    _, y, _, _ = sample(
        2000, 512, 4, snr=0.1, t_noise=True, rng=np.random.default_rng(1)
    )
    assert abs(y.var() - 1) < 0.1


def test_forced_jump_redraws_coefficients():
    _, _, w, _ = sample(
        500, 512, 4, rho=EVAL_RHO, jump_at=256, rng=np.random.default_rng(2)
    )
    step_at_jump = np.abs(w[:, 256] - EVAL_RHO * w[:, 255]).mean()
    step_normal = np.abs(w[:, 200] - EVAL_RHO * w[:, 199]).mean()
    assert step_at_jump > 10 * step_normal


def test_eval_grid_is_deterministic():
    cell = eval_cells()[5]
    a = make_cell(cell, n=16, T=64)
    b = make_cell(cell, n=16, T=64)
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    assert len(eval_cells()) == 16
