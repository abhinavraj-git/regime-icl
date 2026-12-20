"""Gated linear attention with three gate modes, in parallel form plus a slow reference loop.

Normalisation is a LayerNorm over each head's features at each time step, so it is causal.
(The plan's reference code used GroupNorm over (channels, time), which leaks future steps.)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedLinearAttention(nn.Module):
    def __init__(self, dm=128, nh=4, gate="data"):  # gate: none | fixed | data
        super().__init__()
        assert gate in ("none", "fixed", "data")
        self.nh, self.dh, self.gate = nh, dm // nh, gate
        self.qkv = nn.Linear(dm, 3 * dm, bias=False)
        self.out = nn.Linear(dm, dm, bias=False)
        self.norm = nn.LayerNorm(self.dh)  # per head, per time step: causal
        if gate == "data":
            self.g = nn.Linear(dm, nh)
            nn.init.constant_(self.g.bias, 3.0)  # gate starts near sigmoid(3) = 0.95
        elif gate == "fixed":
            self.g_bias = nn.Parameter(torch.full((nh,), 3.0))

    def log_gates(self, h):
        """log a_t for every head and step: (B, nh, T), all <= 0 so decays stay <= 1."""
        B, T, _ = h.shape
        if self.gate == "none":
            return h.new_zeros(B, self.nh, T)
        if self.gate == "fixed":
            return F.logsigmoid(self.g_bias)[None, :, None].expand(B, -1, T)
        return F.logsigmoid(self.g(h)).transpose(1, 2)

    def _qkv(self, h):
        B, T, _ = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.nh, self.dh).unbind(2)
        return (z.transpose(1, 2) for z in (q, k, v))  # each (B, nh, T, dh)

    def _finish(self, o):  # o: (B, nh, T, dh)
        B, _, T, _ = o.shape
        o = self.norm(o)  # normalise each head at each step only
        return self.out(o.transpose(1, 2).reshape(B, T, -1))

    def forward(self, h):  # parallel form, h: (B, T, dm)
        T = h.shape[1]
        q, k, v = self._qkv(h)
        A = self.log_gates(h).cumsum(-1)  # running sum of log-gates
        D = A[..., :, None] - A[..., None, :]  # log decay from step s to step t
        causal = torch.ones(T, T, dtype=torch.bool, device=h.device).tril()
        decay = D.masked_fill(
            ~causal, float("-inf")
        ).exp()  # exp of a value <= 0: stable
        att = (q @ k.transpose(-1, -2)) / self.dh**0.5 * decay
        return self._finish(att @ v)

    @torch.no_grad()
    def forward_recurrent(self, h):  # slow reference: S_t = a_t S_{t-1} + k_t v_t^T
        B, T, _ = h.shape
        q, k, v = self._qkv(h)
        a = self.log_gates(h).exp()  # (B, nh, T)
        S = h.new_zeros(B, self.nh, self.dh, self.dh)
        outs = []
        for t in range(T):
            S = a[..., t, None, None] * S + k[:, :, t, :, None] * v[:, :, t, None, :]
            outs.append((q[:, :, t, None, :] @ S).squeeze(-2) / self.dh**0.5)
        return self._finish(torch.stack(outs, dim=2))
