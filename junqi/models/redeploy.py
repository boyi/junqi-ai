"""Estimate the value of delaying an attack from matched terminal returns."""

from itertools import combinations
from math import fsum, isfinite, log

import numpy as np
import torch

from junqi.agents.inference import neural_prior
from junqi.search import attack_cost, regroup, riposte
from junqi.search.paired_reply import check

TRAIN = ("167", "167b", "168")
ARMS = ("base", "camp", "develop")
FIELDS = (
    "delay",
    "rank",
    "center",
    "on_flag_wing",
    "early",
    "win",
    "risk",
    "bomb",
    "last",
    "retreat",
    "prior",
    "contacts",
    "exposed",
    "move_bomb",
)
PENALTY = 64.0


def vector(values):
    x = [float(values[k]) for k in FIELDS]
    if not all(map(isfinite, x)):
        raise ValueError("invalid features")
    return x


@torch.no_grad()
def menu(base, v, q):
    """All rows describe choices available before seeing the first response."""
    check(v)
    i, _ = q.attack
    x, g = riposte.features(base.actor.search, v, q.attack)
    prior = dict(zip(v.actions, neural_prior(base.actor, v), strict=True))
    options = {"base": q.attack, "camp": q.camp}
    alt = regroup.develop(base, v, q.attack)
    if alt:
        options["develop"] = alt
    rows = {"base": [0.0] * len(FIELDS)}
    for label, m in options.items():
        if label == "base":
            continue
        # Only quiet alternatives. Enemy reach and friendly opportunities are
        # possibilities before the response, not a simultaneous assignment.
        if v.board[m[1]]:
            raise ValueError("expected a quiet alternative")
        rows[label] = vector(
            {
                "delay": 1,
                "rank": v.board[i],
                "center": i == 32,
                "on_flag_wing": (i % 5 - 2) * (v.board.index(12) % 5 - 2) > 0,
                "early": len(v.history) < 6,
                "win": x["win"],
                "risk": q.risk,
                "bomb": x["same_bomb"],
                "last": x["same_last"],
                "retreat": m == q.camp,
                "prior": log(prior[m] + 1e-7) - log(prior[q.attack] + 1e-7),
                "contacts": len(attack_cost.contacts(g, m)),
                "exposed": len(attack_cost.counters(g, m)),
                "move_bomb": v.board[m[0]] == 10,
            }
        )
    return options, rows


def fit(examples):
    """One layout-role decision gets unit mass, split over all action pairs."""
    if not examples:
        raise ValueError("missing examples")
    x, y, w = [], [], []
    seen = set()
    for e in examples:
        key = tuple(e["key"])
        if key[0] not in TRAIN or key in seen:
            raise ValueError("test batch or duplicate decision")
        seen.add(key)
        rows, points = e["x"], e["y"]
        if set(rows) != set(points) or set(rows) not in (set(ARMS), set(ARMS[:2])):
            raise ValueError("different menus")
        if not all(p in (0, 0.5, 1) for p in points.values()):
            raise ValueError("invalid terminal score")
        pairs = list(combinations([k for k in ARMS if k in rows], 2))
        for a, b in pairs:
            x.append([v - u for u, v in zip(rows[a], rows[b], strict=True)])
            y.append(points[b] - points[a])
            w.append(1 / len(pairs))
    # Center nonconstant delay features against the incumbent's zero vector.
    # Projection on the delay column leaves within-delay differences unchanged.
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w)
    if x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("invalid design")
    delay = x[:, 0]
    if not np.any(delay):
        raise ValueError("no delayed moves")
    center = (w * delay) @ x / ((w * delay) @ delay)
    center[0] = 0.0
    z = x - delay[:, None] * center
    scale = np.maximum(0.1, np.sqrt(w @ (z * z) / w.sum()))
    z /= scale
    lhs = (z.T * w) @ z + np.eye(len(FIELDS)) * PENALTY
    weights = np.linalg.solve(lhs, (z.T * w) @ y)
    return {
        "fields": list(FIELDS),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
    }


def values(model, rows):
    if tuple(model["fields"]) != FIELDS:
        raise ValueError("different feature order")
    result = {}
    for k, row in rows.items():
        a = fsum(
            w * (x - row[0] * c) / s
            for x, c, s, w in zip(
                row, model["center"], model["scale"], model["weights"], strict=True
            )
        )
        if not isfinite(a):
            raise ValueError("invalid prediction")
        result[k] = a
    return result


def select(model, rows):
    scores = values(model, rows)
    return max((a for a in ARMS if a in scores), key=scores.get)


class Player(regroup.Player):
    """Only choose at the initial fork. Later reconsiderations see live replies."""

    def __init__(self, base, risk, model):
        super().__init__(base, risk, "camp")
        self.ranker = model

    def first(self, v, q):
        options, rows = menu(self.base, v, q)
        mode = select(self.ranker, rows)
        return options[mode] if mode != "base" else None
