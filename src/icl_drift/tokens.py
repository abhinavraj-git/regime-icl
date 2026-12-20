"""Delay-safe tokens. Token t = [x_t, x_{t-L}, y_{t-L}, has_label].

y_t never appears in token t or any earlier token, so a causal model cannot see a label early.
"""

from __future__ import annotations

import numpy as np
import torch


def make_tokens(x: torch.Tensor, y: torch.Tensor, L: int) -> torch.Tensor:
    """x: (B, T, d), y: (B, T)  ->  tokens (B, T, 2d + 2)."""
    assert L >= 1, "label delay must be at least 1"
    xl, yl, a = torch.zeros_like(x), torch.zeros_like(y), torch.zeros_like(y)
    xl[:, L:], yl[:, L:], a[:, L:] = x[:, :-L], y[:, :-L], 1.0
    return torch.cat([x, xl, yl[..., None], a[..., None]], dim=-1)


def make_tokens_np(x: np.ndarray, y: np.ndarray, L: int) -> np.ndarray:
    return make_tokens(torch.as_tensor(x), torch.as_tensor(y), L).numpy()
