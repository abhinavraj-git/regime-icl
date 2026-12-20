"""Shared pre-norm backbone so that results differ only by the mixing layer."""

from __future__ import annotations

import torch.nn as nn

from icl_drift.models.attention import CausalSelfAttention
from icl_drift.models.gla import GatedLinearAttention

MODELS = ("transformer", "gla-none", "gla-fixed", "gla-data", "gru")


class Block(nn.Module):
    def __init__(self, dm, mixer):
        super().__init__()
        self.n1, self.n2, self.mix = nn.LayerNorm(dm), nn.LayerNorm(dm), mixer
        self.mlp = nn.Sequential(
            nn.Linear(dm, 4 * dm), nn.GELU(), nn.Linear(4 * dm, dm)
        )

    def forward(self, h):
        h = h + self.mix(self.n1(h))
        return h + self.mlp(self.n2(h))


class SeqRegressor(nn.Module):
    def __init__(self, d_in, kind="gla-data", dm=128, nl=4, nh=4):
        super().__init__()

        def mixer():
            if kind == "transformer":
                return CausalSelfAttention(dm, nh)
            return GatedLinearAttention(
                dm, nh, gate=kind.split("-")[1]
            )  # gla-none / fixed / data

        self.embed = nn.Linear(d_in, dm)
        self.blocks = nn.ModuleList(Block(dm, mixer()) for _ in range(nl))
        self.norm, self.head = nn.LayerNorm(dm), nn.Linear(dm, 1)

    def forward(self, tokens, return_hidden=False):  # (B, T, d_in) -> (B, T)
        h = self.embed(tokens)
        hidden = []
        for b in self.blocks:
            h = b(h)
            hidden.append(h)
        out = self.head(self.norm(h)).squeeze(-1)
        return (out, hidden) if return_hidden else out


class GRURegressor(nn.Module):
    def __init__(self, d_in, dm=128):
        super().__init__()
        self.embed = nn.Linear(d_in, dm)
        self.gru = nn.GRU(dm, dm, num_layers=2, batch_first=True)
        self.head = nn.Linear(dm, 1)

    def forward(self, tokens, return_hidden=False):
        h, _ = self.gru(self.embed(tokens))
        out = self.head(h).squeeze(-1)
        return (out, [h]) if return_hidden else out


def build_model(kind: str, d_in: int, dm=128, nl=4, nh=4) -> nn.Module:
    assert kind in MODELS, f"unknown model {kind}; choose from {MODELS}"
    return (
        GRURegressor(d_in, dm)
        if kind == "gru"
        else SeqRegressor(d_in, kind, dm, nl, nh)
    )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
