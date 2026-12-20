"""Causal softmax self-attention with an ALiBi recency bias (no learned position table)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def alibi_mask(nh, T, device, dtype=torch.float32):
    """(nh, T, T) additive bias: 0 on the diagonal, -slope*(t-s) for the past, -inf for the future."""
    slopes = torch.tensor(
        [2 ** (-8 * (i + 1) / nh) for i in range(nh)], device=device, dtype=dtype
    )
    pos = torch.arange(T, device=device)
    rel = (pos[None, :] - pos[:, None]).to(dtype)  # s - t: <= 0 for the past
    return (slopes[:, None, None] * rel).masked_fill(rel > 0, float("-inf"))


class CausalSelfAttention(nn.Module):
    def __init__(self, dm=128, nh=4):
        super().__init__()
        self.nh, self.dh = nh, dm // nh
        self.qkv = nn.Linear(dm, 3 * dm, bias=False)
        self.out = nn.Linear(dm, dm, bias=False)

    def forward(self, h):  # h: (B, T, dm)
        B, T, _ = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.nh, self.dh).unbind(2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))  # (B, nh, T, dh)
        mask = alibi_mask(self.nh, T, h.device, h.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(o.transpose(1, 2).reshape(B, T, -1))
