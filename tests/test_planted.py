"""Planted-signal test on a small fake prepared dataset (baselines only; no torch needed)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_jane_street import SPLITS, fake  # noqa: E402

from icl_drift.data.jane_street import prepare, save  # noqa: E402
from icl_drift.data.synthetic import sample  # noqa: E402
from icl_drift.planted import real_windows, run  # noqa: E402


@pytest.fixture(scope="module")
def arrays():
    a, m = prepare(
        fake(), SPLITS, n_features=4, first_date=10, stride=8, selector="corr"
    )
    return a, m


def test_sample_uses_given_x():
    x = np.random.default_rng(0).standard_normal((3, 50, 4))
    x2, y, w, clean = sample(3, 50, 4, snr=0.1, rng=np.random.default_rng(1), x=x)
    assert np.array_equal(x2, x)
    assert np.allclose(clean * np.sqrt(1 + 1 / 0.1), (x * w).sum(-1))


def test_real_windows_are_contiguous_rows_of_one_symbol(arrays):
    a, _ = arrays
    W = real_windows(a, "test", d=4, T=16, n=100)
    t = a["test"]
    assert (
        W.shape[1:] == (16, 4) and len(W) == 3 * 2
    )  # 40 test rows per symbol -> 2 windows each
    starts = [t["offsets"][i] + k * 16 for i in range(3) for k in range(2)]
    expected = {
        t["tokens"][s : s + 16, :4].astype(np.float64).tobytes() for s in starts
    }
    assert {w.tobytes() for w in W} == expected


def test_run_baselines_only(arrays, tmp_path):
    a, m = arrays
    save(a, m, tmp_path / "js.npz")
    rows = run(
        tmp_path / "js.npz",
        ckpts=[],
        n=3,
        n_val=3,
        T=32,
        n_boot=50,
        dry=True,
        cells=["smooth-gauss@snr1", "jumps-t@snr0.1"],
    )
    names = {r["model"] for r in rows}
    assert {"kalman", "kalman_robust", "oracle"} <= names and len(rows) == 2 * 7
    for r in rows:
        if r["model"] == "kalman":
            assert r["frac_kalman"] == pytest.approx(1.0)
