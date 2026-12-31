"""Constrain single-token predictions to the full opening inventory."""

import numpy as np

from junqi.models.informed import COUNTS
from junqi.search.evidence import ORIGINS
from junqi.search.sampling import token_support


def fit(rows, support):
    """Scale a 25 by 12 table on feasible edges, including dead tokens.

    A row-wise softmax over log weights plus rank biases has unit row sums.
    The gradient for the biases is the remaining column error, with Hessian
    equal to the sum of the categorical covariances. Initial proportional
    scaling handles ordinary inputs. Bounded Newton steps handle near-fixed
    assignments. Never return an unconverged matrix.
    """
    target = np.asarray(COUNTS[1:], dtype=np.float64)
    w = np.asarray(rows, dtype=np.float64)
    mask = np.asarray([[r in support[t] for r in range(1, 13)] for t in ORIGINS])
    if w.shape != mask.shape or not ((w >= 0) & (w <= 1)).all():
        raise ValueError("invalid rank probabilities")
    if not mask.any(0).all() or not mask.any(1).all():
        raise ValueError("empty rank or token support")
    w = np.where(mask, np.maximum(w, 1e-7), 0)
    for it in range(48):
        w /= w.sum(1, keepdims=True)
        totals = w.sum(0)
        error = target - totals
        if np.abs(error).max() <= 1e-8:
            return w
        if it < 8:
            w *= target / totals
        else:
            # Disconnected components admit independent bias offsets.
            h = np.diag(totals + 1e-10) - w.T @ w
            bias = np.linalg.solve(h, error)
            w *= np.exp(bias / max(1, np.abs(bias).max() / 2))
    raise ArithmeticError("rank inventory did not converge")


def project(ev, rows):
    return fit(rows, token_support(ev))
