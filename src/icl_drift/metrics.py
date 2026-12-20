"""Metrics. Every metric lives in exactly one function. Arrays are (N sequences, T steps).

R^2 is zero-mean R^2: 1 - SSE / sum(y^2), pooled over sequences and scored steps. It can be negative.
"""

from __future__ import annotations

import numpy as np


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / (y**2).sum()


def weighted_r2(y, p, w):
    """The Jane Street competition metric."""
    return 1 - (w * (y - p) ** 2).sum() / (w * y**2).sum()


def fraction_of_kalman(y, p, pk):
    return r2(y, p) / r2(y, pk)


def collapse_ratio(p, clean):
    """Spread of predictions vs spread of the oracle. Well below 0.2 = model mostly predicts zero."""
    return p.std() / clean.std()


def _per_seq(y, p):
    return ((y - p) ** 2).sum(1), (y**2).sum(1)


def bootstrap_r2(y, p, n=1000, seed=0):
    """95% CI for pooled R^2, resampling whole sequences."""
    sse, sst = _per_seq(y, p)
    idx = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    stats = 1 - sse[idx].sum(1) / sst[idx].sum(1)
    return np.percentile(stats, [2.5, 97.5])


def bootstrap_fraction(y, p, pk, n=1000, seed=0):
    """Paired 95% CI for R^2(model) / R^2(Kalman): same resampled sequences for both."""
    sse, sst = _per_seq(y, p)
    ssek, _ = _per_seq(y, pk)
    idx = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    st = sst[idx].sum(1)
    stats = (1 - sse[idx].sum(1) / st) / (1 - ssek[idx].sum(1) / st)
    return np.percentile(stats, [2.5, 97.5])


def recovery_curve(y, p, clean, jump_at=256, horizon=128):
    """Mean excess squared error over the oracle vs steps since a forced jump."""
    err_m, err_o = (y - p) ** 2, (y - clean) ** 2
    return (err_m - err_o)[:, jump_at : jump_at + horizon].mean(0)


def summarize(y, p, clean, pk, start, n_boot=1000):
    """All synthetic metrics for one (method, cell). `start` = first scored step."""
    y, p, clean, pk = (a[:, start:] for a in (y, p, clean, pk))
    lo, hi = bootstrap_r2(y, p, n_boot)
    flo, fhi = bootstrap_fraction(y, p, pk, n_boot)
    return dict(
        r2=r2(y, p),
        r2_lo=lo,
        r2_hi=hi,
        frac_kalman=fraction_of_kalman(y, p, pk),
        fk_lo=flo,
        fk_hi=fhi,
        collapse=collapse_ratio(p, clean),
    )
