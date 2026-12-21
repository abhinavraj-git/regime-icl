"""Stronger classical opponents for the cells where plain Kalman is not optimal.

kalman_rj = Kalman filter with two optional upgrades, vectorised over sequences:
  * jump-aware (p_jump > 0): two-mode GPB1 / IMM-style filter. Each step the coefficients either
    drift (w_t = rho * w_{t-1} + q) or are redrawn from the prior N(0, I/d) with probability p_jump.
    Both modes are updated, weighted by how well each explains the new label, then merged by moment
    matching. With the true p_jump this is near-Bayes-optimal in the jumps-gauss cells.
  * robust (huber = k): Huber-weighted update. A label whose standardised innovation |r| > k gets its
    noise variance inflated by |r| / k, so one fat-tailed outlier cannot drag the estimate.
    The mode weights use the matching Huber pseudo-likelihood, so outliers are not mistaken for jumps.
With p_jump = 0 and huber = None it is exactly kalman_ar1.

Same conventions as kalman.py: float64 on CPU, labels visible only up to t - L, predict 0 for t < L.
"""

from __future__ import annotations

import itertools

import numpy as np

from icl_drift.baselines.kalman import KALMAN_GRID


def _vec(a, n):
    return np.broadcast_to(np.asarray(a, float), (n,)).copy()


def _update(m, P, xs, ys, sigma2, huber):
    """One measurement update for every sequence. Returns new mean, covariance, log-likelihood."""
    Px = np.einsum("nij,nj->ni", P, xs)
    xPx = (xs * Px).sum(-1)
    S = xPx + sigma2
    e = ys - (xs * m).sum(-1)
    r = e / np.sqrt(S)
    if huber is None:
        S_eff = S
        loss = 0.5 * r**2
    else:
        a = np.abs(r)
        wgt = np.minimum(1.0, huber / np.maximum(a, 1e-12))  # Huber weight psi(r) / r
        S_eff = xPx + sigma2 / wgt  # outlier -> larger effective noise -> smaller gain
        loss = np.where(a <= huber, 0.5 * r**2, huber * a - 0.5 * huber**2)
    K = Px / S_eff[:, None]
    m = m + K * e[:, None]
    P = P - K[:, :, None] * Px[:, None, :]
    return m, P, -0.5 * np.log(S) - loss


def kalman_rj(x, y, rho, snr, p_jump=0.0, huber=None, L=1):
    """x: (N,T,d), y: (N,T) scaled targets. rho, snr, p_jump: scalar or (N,). huber: None or k > 0.

    Forecast L steps ahead: E[w_t | w_{t-L}] = ((1 - p_jump) * rho)^L * w_{t-L}, since a jump resets
    the mean to 0.
    """
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    N, T, d = x.shape
    rho, snr, pj = _vec(rho, N), _vec(snr, N), _vec(p_jump, N)
    sigma2 = 1.0 / snr
    c = np.sqrt(1 + sigma2)  # target scaling used by the generator
    yr = y * c[:, None]  # undo the scaling
    Q = ((1 - rho**2) / d)[:, None, None] * np.eye(d)
    prior = np.broadcast_to(np.eye(d) / d, (N, d, d))
    jumping = bool((pj > 0).any())
    log_stay = np.log1p(-np.minimum(pj, 1 - 1e-12))
    log_jump = np.log(np.maximum(pj, 1e-300))

    m = np.zeros((N, d))
    P = prior.copy()
    pred = np.zeros((N, T))
    fwd = ((1 - pj) * rho) ** L
    for t in range(L, T):
        s = t - L  # newest visible label
        xs, ys = x[:, s], yr[:, s]
        if s == 0:
            m, P, _ = _update(m, P, xs, ys, sigma2, huber)
        else:
            mA = rho[:, None] * m  # mode A: keep drifting
            PA = (rho**2)[:, None, None] * P + Q
            mA, PA, llA = _update(mA, PA, xs, ys, sigma2, huber)
            if jumping:
                mB, PB, llB = _update(
                    np.zeros((N, d)), prior.copy(), xs, ys, sigma2, huber
                )
                z = np.clip((log_stay + llA) - (log_jump + llB), -700, 700)
                wB = 1.0 / (
                    1.0 + np.exp(z)
                )  # posterior probability that a jump just happened
                wA = 1.0 - wB
                m = wA[:, None] * mA + wB[:, None] * mB
                dA, dB = mA - m, mB - m
                P = wA[:, None, None] * (PA + dA[:, :, None] * dA[:, None, :]) + wB[
                    :, None, None
                ] * (PB + dB[:, :, None] * dB[:, None, :])
            else:
                m, P = mA, PA
        pred[:, t] = fwd * (x[:, t] * m).sum(-1) / c
    return pred


ROBUST_GRID = dict(
    p_jump=[0.0, 1e-3, 3e-3, 1e-2, 3e-2],
    huber=[None, 3.0, 2.0, 1.5, 1.0],
)


def tune_robust(x, y, L, score, start):
    """Coordinate search, starting from the tuned plain Kalman (start = dict(rho=..., snr=...)).

    1) grid p_jump x huber at the start's rho, snr   2) re-grid rho x snr at the best p_jump, huber.
    Both grids contain the starting point, so the result never scores below tuned plain Kalman.
    """
    rho, snr = start["rho"], start["snr"]
    best, best_s = None, -np.inf
    for pj, h in itertools.product(ROBUST_GRID["p_jump"], ROBUST_GRID["huber"]):
        s = score(kalman_rj(x, y, rho, snr, pj, h, L))
        if s > best_s:
            best, best_s = dict(rho=rho, snr=snr, p_jump=pj, huber=h), s
    pj, h = best["p_jump"], best["huber"]
    for snr2, omr in itertools.product(
        KALMAN_GRID["snr"], KALMAN_GRID["one_minus_rho"]
    ):
        s = score(kalman_rj(x, y, 1 - omr, snr2, pj, h, L))
        if s > best_s:
            best, best_s = dict(rho=1 - omr, snr=snr2, p_jump=pj, huber=h), s
    return best
