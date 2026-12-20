"""Delay-aware Kalman filter for AR(1)-drifting regression coefficients, vectorised over sequences.

With Gaussian noise and smooth drift this computes the exact posterior mean: the achievable optimum.
All arithmetic is float64 on CPU (Apple's MPS has no float64).
"""

from __future__ import annotations

import itertools

import numpy as np


def _vec(a, n):
    return np.broadcast_to(np.asarray(a, float), (n,)).copy()


def kalman_ar1(x, y, rho, snr, L=1):
    """x: (N,T,d), y: (N,T) scaled targets. rho, snr: scalar or (N,). Returns predictions (N,T).

    At time t only labels up to t-L are visible:  y_hat_t = rho^L * x_t . E[w_{t-L} | y_{<=t-L}] / c
    Steps with no visible label yet (t < L) predict 0.
    """
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    N, T, d = x.shape
    rho, snr = _vec(rho, N), _vec(snr, N)
    sigma2 = 1.0 / snr  # noise variance
    c = np.sqrt(1 + sigma2)  # target scaling used by the generator
    yr = y * c[:, None]  # undo the scaling
    Q = ((1 - rho**2) / d)[:, None, None] * np.eye(d)  # drift noise per step

    m = np.zeros((N, d))  # belief mean
    P = np.broadcast_to(
        np.eye(d) / d, (N, d, d)
    ).copy()  # belief covariance = stationary prior
    pred = np.zeros((N, T))
    rL = rho**L
    for t in range(L, T):
        s = t - L  # newest visible label
        if s > 0:  # PREDICT: carry belief from s-1 to s
            m = rho[:, None] * m
            P = (rho**2)[:, None, None] * P + Q
        xs = x[:, s]  # UPDATE with label s
        Px = np.einsum("nij,nj->ni", P, xs)
        S = (xs * Px).sum(-1) + sigma2
        K = Px / S[:, None]
        m = m + K * (yr[:, s] - (xs * m).sum(-1))[:, None]
        P = P - K[:, :, None] * Px[:, None, :]
        pred[:, t] = rL * (x[:, t] * m).sum(-1) / c  # forecast L steps ahead
    return pred


KALMAN_GRID = dict(
    snr=[1.0, 0.3, 0.1, 0.03, 0.01, 0.003],
    one_minus_rho=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
)


def tune_kalman(x, y, L, score):
    """Grid-search the drift (rho) and noise (snr) Kalman assumes. Used where the truth is unknown."""
    best, best_s = None, -np.inf
    for snr, omr in itertools.product(KALMAN_GRID["snr"], KALMAN_GRID["one_minus_rho"]):
        s = score(kalman_ar1(x, y, 1 - omr, snr, L))
        if s > best_s:
            best, best_s = dict(rho=1 - omr, snr=snr), s
    return best
