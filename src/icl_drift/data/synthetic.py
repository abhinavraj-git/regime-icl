"""Synthetic drifting linear-regression worlds with a known optimal predictor.

y_t = (w_t . x_t + sigma * eps_t) / sqrt(1 + sigma^2),   sigma^2 = 1 / SNR
w_t = rho * w_{t-1} + sqrt((1 - rho^2) / d) * z_t        (AR(1) drift, Var(w) = I/d)
With probability p_jump per step, w_t is redrawn from N(0, I/d)  (regime change).
eps_t is N(0, 1) or Student-t(3) / sqrt(3)  (unit variance, fat tails).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SNRS = (1.0, 0.1, 0.03, 0.01)
KINDS = ("smooth-gauss", "smooth-t", "jumps-gauss", "jumps-t")
EVAL_RHO = 0.999  # 1 - rho = 1e-3: a coefficient "remembers" ~500 steps
EVAL_P_JUMP = 0.005  # about one regime change every 200 steps in jump cells
EVAL_SEED, VAL_SEED, RECOVERY_SEED = 0, 1, 2


def sample(
    B,
    T=512,
    d=4,
    snr=0.1,
    rho=0.999,
    p_jump=0.0,
    t_noise=False,
    jump_at=None,
    rng=None,
    x=None,
):
    """Draw B sequences. Task parameters may be scalars or arrays of length B.
    x: optional (B,T,d) inputs to use instead of N(0,1) draws (planted-signal test on real features).

    Returns x (B,T,d), y (B,T), true w (B,T,d), clean target (B,T) = the oracle's prediction.
    """
    rng = rng if rng is not None else np.random.default_rng()
    snr, rho, p_jump = (
        np.broadcast_to(np.asarray(a, float), (B,)) for a in (snr, rho, p_jump)
    )
    t_noise = np.broadcast_to(np.asarray(t_noise, bool), (B,))

    if x is None:
        x = rng.standard_normal((B, T, d))
    else:
        x = np.asarray(x, np.float64)
        assert x.shape == (B, T, d), f"x has shape {x.shape}, expected {(B, T, d)}"
    w = np.empty((B, T, d))
    w[:, 0] = rng.standard_normal((B, d)) / np.sqrt(d)
    s = np.sqrt((1 - rho**2) / d)[:, None]
    for t in range(1, T):
        w[:, t] = rho[:, None] * w[:, t - 1] + s * rng.standard_normal((B, d))
        jump = rng.random(B) < p_jump
        if jump_at is not None and t == jump_at:
            jump[:] = True
        if jump.any():
            w[jump, t] = rng.standard_normal((int(jump.sum()), d)) / np.sqrt(d)

    signal = (x * w).sum(-1)  # variance ~ 1
    eps = np.where(
        t_noise[:, None],
        rng.standard_t(3, (B, T)) / np.sqrt(3),  # fat tails, unit variance
        rng.standard_normal((B, T)),
    )
    sigma = np.sqrt(1 / snr)[:, None]
    c = np.sqrt(1 + sigma**2)  # scale so Var(y) ~ 1
    return x, (signal + sigma * eps) / c, w, signal / c


def sample_task_params(rng, B, progress, curriculum=0.2):
    """Per-sequence task parameters for training on the mixed distribution.
    For the first `curriculum` fraction of training, SNR comes only from [0.1, 1]."""
    lo = np.log(0.1) if progress < curriculum else np.log(0.003)
    return dict(
        snr=np.exp(rng.uniform(lo, 0.0, B)),
        rho=1 - np.exp(rng.uniform(np.log(1e-4), np.log(1e-2), B)),
        p_jump=rng.choice([0.0, EVAL_P_JUMP], B),
        t_noise=rng.random(B) < 0.5,
    )


@dataclass(frozen=True)
class Cell:
    """One of the 16 evaluation settings: an SNR x a world type."""

    snr: float
    kind: str

    @property
    def name(self) -> str:
        return f"{self.kind}@snr{self.snr:g}"

    @property
    def params(self) -> dict:
        return dict(
            snr=self.snr,
            rho=EVAL_RHO,
            p_jump=EVAL_P_JUMP if self.kind.startswith("jumps") else 0.0,
            t_noise=self.kind.endswith("-t"),
        )


def eval_cells():
    return [Cell(snr, kind) for snr in SNRS for kind in KINDS]


def make_cell(cell: Cell, n=2000, T=512, d=4, split="eval"):
    """Deterministic data for one grid cell. split: 'eval' (seed 0) or 'val' (seed 1)."""
    base = {"eval": EVAL_SEED, "val": VAL_SEED}[split]
    rng = np.random.default_rng([base, eval_cells().index(cell)])
    return sample(n, T, d, rng=rng, **cell.params)


def make_recovery_set(n=2000, T=512, d=4, snr=0.1, jump_at=256):
    """Smooth Gaussian drift with exactly one forced regime change at `jump_at`."""
    rng = np.random.default_rng([RECOVERY_SEED])
    return sample(
        n,
        T,
        d,
        snr=snr,
        rho=EVAL_RHO,
        p_jump=0.0,
        t_noise=False,
        jump_at=jump_at,
        rng=rng,
    )
