"""A single opponent can have two profitable captures. Compare both choices."""

from functools import lru_cache
from math import fsum

import torch

from junqi.models import riposte as model
from junqi.search import front_cover, handoff_forecast, horizon, paired_reserve, riposte
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.tree import Simulation

COUNT = 12
SEED = 16827
MODES = ("camp", "crossfire", "save", "balance", "value")


def shared(v, q):
    """Can the same defender instead take an officer at least as strong?"""
    check(v)
    g = Guard(v, Evidence(v.history))
    i, j = q.attack
    same = {x: r for x, y, r in riposte.challenges(g, q.attack) if y == j}
    return {
        (x, y)
        for x, y, r in riposte.challenges(g, q.camp)
        if x in same and y != q.camp[1] and v.board[y] >= v.board[i] and same[x] & r
    }


def inventory(board):
    senior = sum(7 <= r <= 9 for r in board)
    enemy = sum(-9 <= r <= -7 for r in board)
    bombs = board.count(10) - board.count(-10)
    return senior, senior - enemy, bombs


def diff(values):
    if len(values) != COUNT * 2:
        raise ValueError("unpaired samples")
    return fsum(b - a for a, b in zip(values[::2], values[1::2], strict=True)) / COUNT


def compare(base, v, q, worlds):
    """First reply searched from scratch. Tail uses each player's own policy."""
    sims = []
    for b in worlds:
        for m in (q.attack, q.camp):
            s = Simulation(b, v.history)
            if (
                s.game.current_player() != 0
                or s.game.is_terminal()
                or s.decision() != v
            ):
                raise ValueError("different observation")
            s.move(m)
            sims.append(s)

    @lru_cache(maxsize=512)
    def choose(view, mode):
        return handoff_forecast.choose(base, view, mode)

    result = {"shared": len(shared(v, q))}
    for ply in range(2, 13):
        for s in sims:
            if not s.game.is_terminal():
                u = s.decision()
                s.move(choose(u, "search" if ply == 2 else "tail"))
        if ply not in (2, 12):
            continue
        stocks = [inventory(s.game.get_global_state()[0]) for s in sims]
        for key, values in zip(
            ("ours", "senior", "bomb"), zip(*stocks, strict=True), strict=True
        ):
            result[key + str(ply)] = diff(values)
    result["value"] = diff(horizon.estimate(base.actor.search.outcome, sims))
    result["recapture"] = (
        sum(
            len(s.prefix) > 1
            and s.prefix[0][3] == 1
            and s.prefix[1][2] == q.attack[1]
            and s.prefix[1][3] in (1, 3)
            for s in sims[::2]
        )
        / COUNT
    )
    return result


@torch.no_grad()
def forecast(base, v, q):
    check(v)
    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=COUNT, seed=SEED
    )
    if len(worlds) != COUNT:
        raise ValueError("missing armies")
    return compare(base, v, q, worlds)


def choices(z):
    return {
        "camp": True,
        "crossfire": not z["shared"],
        "save": z["ours2"] > 0,
        "balance": z["senior12"] + z["bomb12"] > 0,
        "value": z["value"] > 0,
    }


class Player(front_cover.Player):
    def __init__(self, base, model, mode):
        if mode not in MODES:
            raise ValueError("unknown response")
        super().__init__(base, model)
        self.mode = mode

    def decisions(self, v, q):
        return choices(forecast(self.base, v, q))

    def change(self, v, q):
        return q.camp if self.decisions(v, q)[self.mode] else q.attack


SIGNALS = (
    "shared",
    "recapture",
    "ours2",
    "senior2",
    "bomb2",
    "ours12",
    "senior12",
    "bomb12",
    "value",
)


def learn(forks):
    """Map paired advantages from [-1,1] to fractional logistic targets."""
    if any(r["key"][0] not in model.CHECK for r in forks):
        raise ValueError("unseen group in training")
    return model.solve(
        [model.vector(r["z"], SIGNALS) for r in forks],
        [(1 + r["score"] - r["base"]) / 2 for r in forks],
    )


def prefer(weights, z):
    return model.probability(weights, model.vector(z, SIGNALS)) > 0.5


class Learned(front_cover.Player):
    def __init__(self, base, head, weights):
        super().__init__(base, head)
        self.weights = weights

    def change(self, v, q):
        return q.camp if prefer(self.weights, forecast(self.base, v, q)) else q.attack
