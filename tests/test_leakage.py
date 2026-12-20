import numpy as np
import pytest
import torch

from icl_drift.data.synthetic import sample
from icl_drift.tokens import make_tokens


@pytest.mark.parametrize("L", [1, 16, 64])
def test_label_only_enters_L_steps_later(L):
    x, y, _, _ = sample(2, 128, 4, rng=np.random.default_rng(0))
    x, y = torch.tensor(x), torch.tensor(y)
    s = 50
    y2 = y.clone()
    y2[:, s] += 100.0  # change one label
    diff = (make_tokens(x, y, L) - make_tokens(x, y2, L)).abs().sum(-1)  # (B, T)
    changed = torch.nonzero(diff[0]).flatten().tolist()
    assert changed == [s + L]  # appears exactly L steps later, nowhere earlier


def test_token_layout():
    x, y, _, _ = sample(1, 10, 4, rng=np.random.default_rng(1))
    tok = make_tokens(torch.tensor(x), torch.tensor(y), L=2)
    assert tok.shape == (1, 10, 2 * 4 + 2)
    assert torch.all(tok[0, :2, -1] == 0) and torch.all(
        tok[0, 2:, -1] == 1
    )  # has_label flag
    assert torch.allclose(tok[0, 5, 4:8], torch.tensor(x[0, 3]))  # x_{t-L}
    assert torch.isclose(tok[0, 5, 8], torch.tensor(y[0, 3]))  # y_{t-L}
