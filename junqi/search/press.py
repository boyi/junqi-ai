"""Learn when two different opponents would both punish delaying a capture."""

from functools import lru_cache
from math import fsum

import torch

from junqi.models import riposte
from junqi.search import (
    front_cover,
    handoff_forecast,
    matched,
    paired_reserve,
    regroup,
    tempo_cover,
)
from junqi.search.paired_reply import check

STYLES = ("fast", "tail")
# Reply predictor for the searched opponent, ordinary greedy policy for the other.
COUNT = 12
SEED = 17123
DEPTH = 10
FIELDS = (
    "contact",
    "later",
    "advance",
    "chain",
    "replace",
    "return",
    "reveal",
    "terminal",
)


def activity(line, result=None):
    """Symmetric continuation counts, solely from events after a proposed move."""
    score = dict.fromkeys(FIELDS, 0)
    streak = {}
    lost = [False, False]
    for k, (s, i, j, c, ours, theirs) in enumerate(line):
        if s != k % 2:
            raise ValueError("out of order")
        sign = 1 - 2 * s
        win = c in (1, 4)
        kill = c in (1, 3, 4)
        fall = c in (2, 3)
        previous = streak.pop(i, 0)
        if kill:
            streak.pop(j, None)
        if not fall:
            streak[j] = previous + int(win)
        # A tie removes both pieces and never counts as a continuing attack.
        score["contact" if k < 2 else "later"] += sign * (int(kill) - int(fall))
        if win:
            score["chain"] += sign * int(previous > 0)
            score["replace"] += sign * int(lost[s])
            score["return"] += sign * int(
                k > 0 and line[k - 1][2] == j and line[k - 1][3] == 1
            )
        if not fall and ((j < 30) == (s == 0)):
            score["advance"] += sign
        score["reveal"] += int(theirs >= 0) - int(ours >= 0)
        lost[s] = fall
        lost[1 - s] |= kill
    if result is not None:
        if result not in (0, 0.5, 1):
            raise ValueError("illegal terminal score")
        score["terminal"] = 2 * result - 1
    return score


def rollout(base, risk, v, attack, wait, worlds):
    """Use the same hidden assignments for both choices and both opponent policies."""
    check(v)
    if len(worlds) != COUNT or not front_cover.eligible(v.board, v.moved, attack):
        raise ValueError("incomplete or invalid comparison")
    if attack not in v.actions or wait not in v.actions or v.board[wait[1]]:
        raise ValueError("illegal comparison")
    watch = regroup.Watch(v, attack, wait)

    @lru_cache(maxsize=512)
    def choose(u, style):
        return handoff_forecast.choose(base, u, style)

    @lru_cache(maxsize=32)
    def retry(u, move):
        return regroup.assess(base, risk, watch, u, move).move or move

    out = {}
    for style in STYLES:
        rows = []
        for k, sim in enumerate(matched.starts(v, attack, wait, worlds)):
            pending = bool(k % 2)
            while len(sim.prefix) < DEPTH and not sim.game.is_terminal():
                u = sim.decision()
                away = sim.game.current_player()
                a = choose(u, style if away else "tail")
                if pending and not away:
                    due = watch.due(u)
                    pending = bool(due and due != a)
                    if due == a:
                        a = retry(u, a)
                sim.move(a)
            y = (1 + sim.game.get_rewards()[0]) / 2 if sim.game.is_terminal() else None
            rows.append(activity(sim.prefix, y))
        out[style] = {
            key: fsum(
                b[key] - a[key] for a, b in zip(rows[::2], rows[1::2], strict=True)
            )
            / COUNT
            for key in FIELDS
        }
    return out


@torch.no_grad()
def forecast(base, risk, v, attack, wait):
    check(v)
    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=COUNT, seed=SEED
    )
    return rollout(base, risk, v, attack, wait, worlds)


def estimates(weights, features):
    if tuple(weights["fields"]) != FIELDS:
        raise ValueError("unexpected feature order")
    return {
        s: riposte.probability(weights[s], riposte.vector(features[s], FIELDS))
        for s in STYLES
    }


def delay(scores):
    """Keep the protected decision unless both models prefer the immediate attack."""
    return any(scores[s] >= 0.5 for s in STYLES)


def dominated(features):
    """Both opponents predict fewer net captures, incursions and repeat wins."""

    def worse(row):
        return (
            row["contact"] + row["later"] < 0
            and row["advance"] < 0
            and row["chain"] < 0
        )

    return all(worse(features[s]) for s in STYLES)


class Initiative(tempo_cover.Player):
    def first(self, v, q):
        a = super().first(v, q)
        if a and not dominated(forecast(self.base, self.model, v, q.attack, a)):
            return a


class Player(tempo_cover.Player):
    def __init__(self, base, risk, weights):
        super().__init__(base, risk)
        self.weights = weights

    def first(self, v, q):
        wait = super().first(v, q)
        if wait:
            x = forecast(self.base, self.model, v, q.attack, wait)
            if delay(estimates(self.weights, x)):
                return wait
