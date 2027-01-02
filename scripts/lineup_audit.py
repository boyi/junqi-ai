"""How predictable are held-out positions to an observer remembering earlier armies?"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.formation_pool import WEB
from scripts import formation_arena as arena
from scripts import formation_eval
from scripts import lineup_balance as balance
from scripts import lineup_fit as fit
from scripts import lineup_match as match

METHODS = ("web", "p4", "pick", "balanced")


def samples(model, adjusted, seed, n, split):
    web = arena.sample(arena.stream(seed, ("eval", "web")), WEB, split, n, set())
    slates = list(match.slates(seed, n, split))
    return {
        "web": web,
        "p4": [s[0] for s in slates],
        "pick": [s[match.pick(model, s)] for s in slates],
        "balanced": [s[match.pick(adjusted, s)] for s in slates],
    }


def describe(history, armies):
    a = np.array(armies)
    n = len(a)
    result = formation_eval.audit(history, armies)
    flag = np.argmax(a == 12, axis=1)
    hq = a[np.arange(n), 54 - flag]
    result["locked_senior"] = np.mean((hq >= 7) & (hq <= 9))
    result["center_commander"] = np.mean(a[:, 2] == 9)
    result["edge_bomb_cover"] = sum(
        np.mean((a[:, j] == 10) & (a[:, j + 5] >= 7) & (a[:, j + 5] <= 9))
        for j in (5, 9)
    )
    result["flag_left"] = np.mean(flag == 26)
    result["front_pattern"] = max(Counter(map(tuple, a[:, :5])).values()) / n
    for name, r in (("commander", 9), ("bomb", 10), ("engineer", 1)):
        result[name + "_peak"] = max(np.mean(a == r, 0))
        result[name + "_at"] = np.argmax(np.mean(a == r, 0)) + 30
    return {name: round(float(x), 5) for name, x in result.items()}


def report(model, adjusted):
    known = samples(model, adjusted, 17701, 512, "train")
    unseen = samples(model, adjusted, 17702, 1024, "dev")
    for name in METHODS:
        print(name, describe(known[name], unseen[name]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("price", type=Path)
    a = p.parse_args()
    model = fit.load(a.model)
    report(model, balance.load(model, a.price))
