"""Matched terminal labels for the first uncommitted handoff offered to 140."""

import argparse
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import handoff as policy
from scripts import cost_trial
from scripts import reexposure_games as games
from scripts import reexposure_match as match

OLD = ("163", "163b", "164", "165", "166")


def source(paths):
    seen = set()
    for path in paths:
        for g, _ in match.source([path]):
            key = g["group"], g["game"], g["side"]
            if key in seen:
                raise ValueError("duplicate trajectory")
            seen.add(key)
            yield g


def possible(own, f, h):
    mem = Memory(own, 0, f)
    for e in h:
        side, x, j = e[:3]
        m = x, j
        if (
            not side
            and policy.eligible(mem.board, mem.moved, m)
            and policy.offer(mem.decision(), m)
        ):
            return True
        mem.push(e)
    return False


class Record(policy.Player):
    selected = None

    def choose(self, v, q):
        if self.selected:
            raise ValueError("more than one intervention")
        self.selected = len(v.history), q
        return super().choose(v, q)


@torch.no_grad()
def run(g):
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    info = {k: g[k] for k in cost_trial.KEYS}
    if not possible(own, f, h):
        return info
    base = games.ev.web.player
    line, y, players, opposite = games.verified(b, f, lambda: (Record(base), base))
    choice = players[0].selected
    if choice != opposite[0].selected:
        raise ValueError("different intervention in opposite seat")
    if not choice:
        if line != h:
            raise ValueError("changed the reference without a decision")
        return dict(info, blocked=True)
    t, q = choice
    if line[:t] != h[:t] or tuple(h[t][1:3]) != q.old or tuple(line[t][1:3]) != q.move:
        raise ValueError("wrong divergence")
    prefix = h[:t]
    v = reconstruct(own, 0, f, prefix)
    if policy.offer(v, q.old) != q:
        raise ValueError("different offer")
    match.verify_choice(
        policy.Player(base),
        match.test_views(v, f, prefix),
        None,
        (q.move, policy.State(decided=True)),
    )
    return dict(info, edits=[(t, q.old, q.move)], suffix=line[t:], score=y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    games.write(a.output, a.workers, run, source(a.paths))
