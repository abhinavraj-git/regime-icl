"""Training and evaluating a sequence model on (fake) prepared real data, end to end on CPU."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_jane_street import SPLITS, fake  # noqa: E402

from icl_drift.data.jane_street import prepare, save  # noqa: E402
from icl_drift.data.real_windows import RealData  # noqa: E402


@pytest.fixture(scope="module")
def npz(tmp_path_factory):
    a, m = prepare(
        fake(), SPLITS, n_features=4, first_date=10, stride=8, selector="corr"
    )
    p = tmp_path_factory.mktemp("js") / "js.npz"
    save(a, m, p)
    return p


def test_batches_come_from_train_rows_of_one_symbol(npz):
    data = RealData(npz, T=32)
    tok, y, w = data.batch(np.random.default_rng(0), 16)
    assert tok.shape == (16, 32, 10) and y.shape == w.shape == (16, 32)
    train_rows = {
        data.ser["tokens"][i, t].tobytes()
        for i in range(3)
        for t in range(data.n_train[i])
    }
    assert all(tok[b, t].tobytes() in train_rows for b in range(16) for t in range(32))


def test_eval_windows_cover_val_and_test_once_with_context(npz):
    data = RealData(npz, T=32)
    calls = []

    def fn(tok):
        calls.append(tok.shape[0])
        return np.ones(tok.shape[:2])

    pred = data.predict(fn, keep=16, splits=(1, 2), batch=4)
    assert data.coverage(pred, 1) == 1.0 and data.coverage(pred, 2) == 1.0
    assert np.isnan(pred[~data.ser["valid"]]).all()


def test_train_real_smoke(npz, tmp_path):
    from icl_drift.train import DEFAULTS, train

    cfg = dict(
        DEFAULTS,
        task="real",
        data=str(npz),
        model="gla-data",
        T=32,
        steps=20,
        batch=8,
        eval_every=10,
        log_every=10,
        warmup=5,
        eval_keep=16,
        dm=32,
        nl=1,
        nh=2,
        device="cpu",
        name="real-smoke",
        out_root=str(tmp_path),
        config_path="configs/real_main.yaml",
    )
    best = train(cfg, smoke=True)
    assert best.name == "best.pt" and best.exists()
    assert (tmp_path / "real-smoke" / "real_preds.npz").exists()
