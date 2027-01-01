"""Paired, imperfect-information forecasts from one legal observation."""

from functools import lru_cache
from math import fsum

import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import encode
from junqi.search import handoff, horizon, last_bomb, paired_reserve
from junqi.search.guard import entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import opening
from junqi.search.tree import Simulation

COUNT = 12
SEED = 16731
DEPTH = 12
NAMES = ("fast", "search")


def choose(base, u, mode):
    """One empty-plan decision in the moving player's own orientation."""
    check(u)
    if mode == "search":
        initial = opening(u)
        first = u.history[0][0]
        events = [[s, x, j, c, a, b] for s, x, j, c, _, a, b in u.history]
        if reconstruct(initial, 0, first, events) != u:
            raise ValueError("inconsistent continuation")
        return base.step(initial, 0, first, events)[0]
    if mode not in ("fast", "tail"):
        raise ValueError("unknown forecast")
    actor = base.actor if mode == "tail" else base.actor.search.replies
    return u.actions[int(actor(encode([u], informed=True)).argmax())]


def progress(line, gates, side):
    """First entry into the flag perimeter by a surviving attacker, or flag capture."""
    return next(
        (
            k
            for k, e in enumerate(line, 1)
            if e[0] == side and (e[3] == 4 or e[2] in gates and e[3] in (0, 1))
        ),
        None,
    )


def race(line, flags):
    # Half a pair can finish early. Score both on the same twelve-ply horizon.
    turns = [
        progress(line[:DEPTH], entrances(flags[1 - s]), s) or (DEPTH + 1)
        for s in (0, 1)
    ]
    return (turns[1] - turns[0]) / DEPTH


def outcome(q, line):
    """Track the same occupant. Arrival after a departure is not a handoff."""
    j = q.old[1]
    reply = line[1] if len(line) > 1 else None
    same = bool(reply and reply[1] != j)
    follow = bool(
        same and len(line) > 2 and line[2][1] in q.officers and line[2][2] == j
    )
    win = follow and line[2][3] == 1
    lost = win and len(line) > 3 and line[3][2] == j and line[3][3] in (1, 3)
    return {
        "stay": int(same),
        "follow": int(follow),
        "win": int(win),
        "hold": int(win and not lost),
        "counter": int(bool(reply and reply[3] in (1, 4))),
    }


def route(base, v, q, worlds, mode):
    sims = []
    for b in worlds:
        for m in (q.old, q.move):
            sim = Simulation(b, v.history)
            if (
                sim.game.current_player()
                or sim.game.is_terminal()
                or sim.decision() != v
            ):
                raise ValueError("different observation")
            sim.move(m)
            sims.append(sim)

    # Keying by the complete current observation also ties the two arms at
    # indistinguishable decisions. Never pass the sampled board to choose().
    @lru_cache(maxsize=1024)
    def step(u, model):
        return choose(base, u, model)

    values = {}
    for ply in range(2, DEPTH + 1):
        for sim in sims:
            if not sim.game.is_terminal():
                u = sim.decision()
                sim.move(step(u, mode if ply <= 3 else "tail"))
        if ply in (4, DEPTH):
            values[ply] = horizon.estimate(base.actor.search.outcome, sims)

    # Only hypothetical armies reach the terminal scorer or the critic.
    paired = []
    for k, b in enumerate(worlds):
        flags = (b.index(12), b.index(-12))
        old, new = (s.prefix for s in sims[2 * k : 2 * k + 2])
        row = outcome(q, new)
        row["race"] = race(new, flags) - race(old, flags)
        for ply, scores in values.items():
            row[f"value{ply}"] = scores[2 * k + 1] - scores[2 * k]
        paired.append(row)
    return {key: fsum(row[key] for row in paired) / len(paired) for key in paired[0]}


@torch.no_grad()
def forecast(base, v, q, modes=NAMES):
    check(v)
    if q != handoff.offer(v, q.old):
        raise ValueError("different handoff")
    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=COUNT, seed=SEED
    )
    if len(worlds) != COUNT:
        raise ValueError("missing armies")
    i, j = q.old
    common = {
        "last": int(last_bomb.last(v.board, i)),
        "rank": max(v.board[x] for x in q.officers),
        "direct": int(bool(handoff.shots(v.board, v.actions, j))),
        "depth": j // 5,
        "low": sum(-4 <= b[j] < 0 for b in worlds) / COUNT,
        "strong": sum(b[j] in (-8, -9) for b in worlds) / COUNT,
    }
    return {name: {**common, **route(base, v, q, worlds, name)} for name in modes}


class Learned(handoff.Player):
    """Evaluate one branch choice and let 140 handle all later decisions."""

    def __init__(self, base, heads, mode="search"):
        from junqi.models import handoff as model

        if mode not in model.POLICIES:
            raise ValueError("unknown handoff strategy")
        super().__init__(base)
        self.heads, self.mode = heads, mode

    def evaluate(self, v, q):
        from junqi.models import handoff as model

        x = forecast(self.base, v, q)
        return model.decisions(self.heads, x)

    def choose(self, v, q):
        return self.evaluate(v, q)[self.mode]
