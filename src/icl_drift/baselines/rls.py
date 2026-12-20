"""Classical online baselines, vectorised over sequences:
RLS with a forgetting factor, and ridge regression on a rolling window of recent labels."""

from __future__ import annotations

import itertools

import numpy as np


def rls(x, y, lam, L=1, p0=0.25):
    """Recursive least squares with forgetting factor lam (closer to 1 = longer memory)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    N, T, d = x.shape
    w = np.zeros((N, d))
    P = np.broadcast_to(np.eye(d) * p0, (N, d, d)).copy()
    pred = np.zeros((N, T))
    for t in range(L, T):
        xs = x[:, t - L]  # newest visible label
        Px = np.einsum("nij,nj->ni", P, xs)
        k = Px / (lam + (xs * Px).sum(-1))[:, None]
        w = w + k * (y[:, t - L] - (xs * w).sum(-1))[:, None]
        P = (P - k[:, :, None] * Px[:, None, :]) / lam
        P = 0.5 * (P + P.transpose(0, 2, 1))  # keep it symmetric (numerical safety)
        pred[:, t] = (x[:, t] * w).sum(-1)
    return pred


def rolling_ridge(x, y, window, L=1, alpha=10.0):
    """Ridge fit on the last `window` labelled points (indices t-L-window+1 .. t-L)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    N, T, d = x.shape
    xx = np.einsum("nti,ntj->ntij", x, x).cumsum(1)  # running sums of x x^T
    xy = (x * y[..., None]).cumsum(1)  # running sums of x y
    t = np.arange(L, T)
    hi, lo = t - L, t - L - window
    Sxx, Sxy = xx[:, hi].copy(), xy[:, hi].copy()
    m = lo >= 0
    Sxx[:, m] -= xx[:, lo[m]]  # window sum = cumsum difference
    Sxy[:, m] -= xy[:, lo[m]]
    w = np.linalg.solve(Sxx + alpha * np.eye(d), Sxy[..., None])[..., 0]
    pred = np.zeros((N, T))
    pred[:, L:] = (x[:, L:] * w).sum(-1)
    return pred


RLS_GRID = dict(
    lam=[0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999, 1.0],
    p0=[0.001, 0.003, 0.01, 0.05, 0.25, 1.0],
)
RIDGE_GRID = dict(window=[16, 32, 64, 128, 256], alpha=[1.0, 10.0, 100.0, 1000.0])


def tune_rls(x, y, L, score):
    best, best_s = None, -np.inf
    for lam, p0 in itertools.product(RLS_GRID["lam"], RLS_GRID["p0"]):
        s = score(rls(x, y, lam, L, p0))
        if s > best_s:
            best, best_s = dict(lam=lam, p0=p0), s
    return best


def tune_ridge(x, y, L, score):
    best, best_s = None, -np.inf
    for W, a in itertools.product(RIDGE_GRID["window"], RIDGE_GRID["alpha"]):
        s = score(rolling_ridge(x, y, W, L, a))
        if s > best_s:
            best, best_s = dict(window=W, alpha=a), s
    return best
