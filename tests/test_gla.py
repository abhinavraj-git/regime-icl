import pytest
import torch

from icl_drift.models.gla import GatedLinearAttention


@pytest.mark.parametrize("gate", ["none", "fixed", "data"])
def test_parallel_matches_recurrence(gate):
    torch.manual_seed(0)
    m = GatedLinearAttention(dm=32, nh=4, gate=gate).double()
    h = torch.randn(2, 40, 32, dtype=torch.float64)
    assert torch.allclose(m(h), m.forward_recurrent(h), atol=1e-10)


@pytest.mark.parametrize("gate", ["none", "fixed", "data"])
def test_causal(gate):
    torch.manual_seed(1)
    m = GatedLinearAttention(dm=32, nh=4, gate=gate).double()
    h = torch.randn(1, 30, 32, dtype=torch.float64)
    h2 = h.clone()
    s = 17
    h2[:, s] += 5.0  # change one step
    out, out2 = m(h), m(h2)
    assert torch.allclose(out[:, :s], out2[:, :s])  # nothing before s may change
    assert not torch.allclose(out[:, s], out2[:, s])  # step s itself must react


def test_gates_are_decays():
    m = GatedLinearAttention(dm=32, nh=4, gate="data")
    lg = m.log_gates(torch.randn(3, 20, 32))
    assert lg.shape == (3, 4, 20) and torch.all(lg <= 0)
