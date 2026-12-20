import pytest
import torch

from icl_drift.models.attention import CausalSelfAttention, alibi_mask
from icl_drift.models.backbone import MODELS, build_model, count_params


def test_alibi_mask_shape_and_signs():
    m = alibi_mask(4, 6, "cpu")
    assert m.shape == (4, 6, 6)
    assert torch.all(torch.diagonal(m, dim1=-2, dim2=-1) == 0)  # no penalty on itself
    assert torch.all(torch.isinf(m.triu(1)[m.triu(1) != 0]))  # future = -inf
    assert torch.all(m[:, 5, :5] < 0)  # past is penalised
    assert torch.all(m[:, 5, 0] < m[:, 5, 4])  # older = bigger penalty


def test_attention_is_causal():
    torch.manual_seed(0)
    m = CausalSelfAttention(dm=32, nh=4).double()
    h = torch.randn(1, 30, 32, dtype=torch.float64)
    h2 = h.clone()
    s = 17
    h2[:, s] += 5.0
    out, out2 = m(h), m(h2)
    assert torch.allclose(out[:, :s], out2[:, :s])
    assert not torch.allclose(out[:, s], out2[:, s])


@pytest.mark.parametrize("kind", MODELS)
def test_full_model_shape_and_causality(kind):
    torch.manual_seed(0)
    d_in = 2 * 4 + 2
    m = build_model(kind, d_in, dm=32, nl=2, nh=4).double()
    tok = torch.randn(2, 40, d_in, dtype=torch.float64)
    out = m(tok)
    assert out.shape == (2, 40)
    tok2 = tok.clone()
    s = 25
    tok2[:, s] += 3.0
    assert torch.allclose(out[:, :s], m(tok2)[:, :s])  # no peeking at the future


def test_param_counts_match_plan():
    d_in = 2 * 4 + 2
    n = count_params(build_model("transformer", d_in))
    assert 0.7e6 < n < 0.9e6  # plan says ~0.8M
    for kind in MODELS:
        print(kind, count_params(build_model(kind, d_in)))
