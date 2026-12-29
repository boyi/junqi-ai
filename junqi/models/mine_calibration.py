"""Re-estimate risk at the actual decision boundary of a frozen attacker."""

from math import exp, fsum, isfinite, log, log1p

WIDTH = 7


def logit(p):
    if not isfinite(p) or not -1e-10 <= p <= 1 + 1e-10:
        raise ValueError("invalid probability")
    p = min(max(p, 1e-5), 1 - 1e-5)
    return log(p) - log1p(-p)


def features(prob, j, ply):
    if not 0 <= j < 10 or ply < 0:
        raise ValueError("invalid mine query")
    single, joint = prob
    col = j % 5
    return (
        1.0,
        logit(single),
        logit(joint),
        float(j >= 5),
        float(col in (0, 4)),
        float(col == 2),
        log1p(ply / 20),
    )


def risk(weights, prob, j, ply):
    z = fsum(w * x for w, x in zip(weights, features(prob, j, ply), strict=True))
    return 1 / (1 + exp(-max(-60, min(60, z))))
