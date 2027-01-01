"""Sign-constrained comparisons, preserving the original ridge penalty in raw coordinates."""

import numpy as np

from junqi.search.advantage import WIDTH, model

# 7..9 are first-fight win/loss/trade, 12..14 material gain and
# local/global counterattack costs, 15..19 four value estimates and reward.
POSITIVE = (7, 12, 15, 16, 17, 18, 19)
NEGATIVE = (6, 8, 13, 14)
MODES = ("ridge", "loss", "signed", "net")


def basis(mode):
    if mode not in MODES:
        raise ValueError("unknown constraints")
    t = np.eye(WIDTH)
    if mode == "ridge":
        return t, ()
    if mode == "loss":
        t[8, 8] = -1
        return t, (8,)
    for i in NEGATIVE:
        t[i, i] = -1
    if mode == "net":
        # Transform risk columns to gain - risk. Trading a possible
        # counter-loss for an equal certain loss cannot improve material.
        t[12, 13] = t[12, 14] = 1
    return t, POSITIVE + NEGATIVE


def residual(h, z, rhs, positive):
    grad = h @ z - rhs
    test = z - grad
    ix = list(positive)
    test[ix] = np.maximum(0, test[ix])
    return float(np.abs(test - z).max())


def solve(x, y, mode="net"):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        y.ndim != 1
        or not len(y)
        or x.shape != (len(y), WIDTH)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid regression data")
    t, positive = basis(mode)
    h = t.T @ (x.T @ x + 16 * np.eye(WIDTH)) @ t
    rhs = t.T @ (x.T @ y)
    z = np.linalg.solve(h, rhs)
    if positive:
        z[list(positive)] = np.maximum(0, z[list(positive)])
        # Strict convexity plus the projected gradient test specifies the
        # optimum. An incomplete fit must never become a playable model.
        for _ in range(12000):
            for i in range(WIDTH):
                a = z[i] + (rhs[i] - h[i] @ z) / h[i, i]
                z[i] = max(0, a) if i in positive else a
            if residual(h, z, rhs, positive) < 1e-9:
                break
        else:
            raise ArithmeticError("constrained regression did not converge")
    return (t @ z).tolist()


def validate(weights, mode):
    t, positive = basis(mode)
    result = model(weights, 0.0)
    z = np.linalg.solve(t, np.asarray(result[0]))
    if any(z[i] < -1e-12 for i in positive):
        raise ValueError("inconsistent coefficient signs")
    return result
