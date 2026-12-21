"""Real-data windows for training and evaluating sequence models on the prepared Jane Street tokens.

Training: random windows of T consecutive TRAIN rows of one symbol (symbols drawn in proportion to rows).
Evaluation: each symbol's whole series (train -> val -> test, date order) is cut into windows of T with
stride `keep`; each window predicts only its last `keep` rows, so every scored row has >= T - keep rows of
context and a row is predicted exactly once. Only windows whose kept rows touch val/test are run.
"""

from __future__ import annotations

import numpy as np

from icl_drift.data.jane_street import load
from icl_drift.real_baselines import scores, to_series


class RealData:
    def __init__(self, path, T=512):
        arrays, self.meta = load(path)
        self.ser = to_series(arrays)
        self.T = T
        S = self.ser["tokens"].shape[0]
        self.n_train = np.array(
            [
                int(((self.ser["split"][i] == 0) & self.ser["valid"][i]).sum())
                for i in range(S)
            ]
        )
        ok = self.n_train > T
        self.p = np.where(ok, self.n_train - T, 0).astype(float)
        self.p /= self.p.sum()
        self.d_in = self.ser["tokens"].shape[2]

    def batch(self, rng, B):
        """(tokens, y, weight) float32 arrays of shape (B, T, d_in), (B, T), (B, T) from train rows."""
        sym = rng.choice(len(self.p), size=B, p=self.p)
        starts = rng.integers(0, self.n_train[sym] - self.T + 1)
        idx = starts[:, None] + np.arange(self.T)[None, :]
        tok = self.ser["tokens"][sym[:, None], idx]
        return (
            tok,
            self.ser["y"][sym[:, None], idx],
            self.ser["weight"][sym[:, None], idx],
        )

    def eval_windows(self, keep=256, splits=(1, 2)):
        """List of (symbol index, start) for windows whose kept rows touch the given splits."""
        T, out = self.T, []
        for i in range(self.ser["tokens"].shape[0]):
            n = int(self.ser["valid"][i].sum())
            sp = self.ser["split"][i, :n]
            for s in range(0, n - T + 1, keep):
                if np.isin(sp[s + T - keep : s + T], splits).any():
                    out.append((i, s))
            last = n - T  # a final window so the tail of the series is covered too
            if (
                last > 0
                and last % keep
                and np.isin(sp[last + T - keep :], splits).any()
            ):
                out.append((i, last))
        return out

    def predict(self, model_fn, keep=256, splits=(1, 2), batch=64):
        """model_fn: (B, T, d_in) float32 array -> (B, T) predictions. Returns (S, Tmax) with NaN where
        nothing was predicted."""
        T = self.T
        pred = np.full(self.ser["y"].shape, np.nan)
        wins = self.eval_windows(keep, splits)
        for b in range(0, len(wins), batch):
            chunk = wins[b : b + batch]
            sym = np.array([c[0] for c in chunk])
            st = np.array([c[1] for c in chunk])
            idx = st[:, None] + np.arange(T)[None, :]
            p = model_fn(self.ser["tokens"][sym[:, None], idx])
            for j, (i, s) in enumerate(chunk):
                pred[i, s + T - keep : s + T] = p[j, T - keep :]
        return pred

    def score(self, pred, split_code, n_boot=1000):
        """Weighted R² etc. on one split. Rows never predicted count as 0 (none should exist past the
        first T - keep rows of each series, which are training rows)."""
        return scores(self.ser, np.nan_to_num(pred), split_code, n_boot)

    def coverage(self, pred, split_code):
        m = self.ser["valid"] & (self.ser["split"] == split_code)
        return float(np.isfinite(pred[m]).mean())
