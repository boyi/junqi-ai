"""Vary the arriving rank after a fixed public prefix. Not a win-rate sample."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.search import rail_intent
from junqi.search.evidence import Evidence
from junqi.search.sampling import opening
from scripts import reexposure_games as games
from scripts import route_variants, unblock_audit, unblock_games, unblock_trial
from scripts.branch_audit import unchanged


def roots(v, old, first, h):
    # Rebuild 181's state from its own decisions before the first departure.
    incumbent, _ = unblock_games.players()
    own = opening(v)
    pending = None
    for k in range(first, len(h), 2):
        m, pending = incumbent.step(own, 0, first, h[:k], pending)
        if list(m) != h[k][1:3]:
            raise ValueError("not an incumbent prefix")
    a = incumbent.step(own, 0, first, h, pending)
    b = unblock_trial.candidate(False).step(own, 0, first, h, pending)
    if a[0] != old or a[0] == b[0]:
        raise ValueError("expected an exit and a guard")
    return a, b


def jobs(n):
    for tag, v, old in unblock_audit.fixtures():
        if tag not in ("151b-15", "152-128"):
            continue
        h = route_variants.public(v)
        first = h[0][0]
        actions = roots(v, old, first, h)
        x = v.history[-1][2]
        ev = Evidence(v.history)
        rows = games.ev.web.player.actor.search.distribution(ev, v.history).tolist()
        burn = rail_intent.COUNT
        seen = set()
        for i, (_, a, b) in enumerate(rail_intent.pairs(v, x, rows, burn + n)):
            for label, assignment in (("engineer", a), ("other", b)):
                army = opening(v)
                for j, r in assignment.items():
                    army[j] = -r
                key = tuple(army)
                repeated = key in seen
                seen.add(key)
                if i < burn:
                    continue
                if len(list(unchanged(v, army, first, h))) != 2:
                    raise ValueError("invalid prefix")
                yield tag, i - burn, label, army, first, h, actions, repeated


@torch.no_grad()
def run(job):
    tag, i, label, army, first, h, actions, repeated = job
    arena = games.ev.arena
    result = {"tag": tag, "pair": i, "label": label, "repeated": repeated}
    for name, player, (m, post) in zip(
        ("base", "score"),
        (unblock_games.players()[0], unblock_trial.candidate(False)),
        actions,
        strict=True,
    ):
        # Both proposals are quiet. Resume on our next turn with this
        # decision's commitment, and let 061 freely choose its first reply.
        prefix = h + [[0, *m, 0, -1, -1]]
        wrapped = route_variants.Resume(player, post, len(h) + 2)
        line, score = arena.play(wrapped, army, first, 0, prefix=prefix)
        if (
            arena.play(wrapped, army, first, 1, prefix=prefix) != (line, score)
            or line[: len(prefix)] != prefix
            or arena.result(army, first, line) != score
        ):
            raise ValueError("changed seat, prefix or terminal")
        result[name] = score
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.ev.web.setup()
    with torch.no_grad():
        schedule = list(jobs(a.pairs))
    games.write(a.output, a.workers, run, schedule)
    with a.output.open() as stream:
        rows = list(map(json.loads, stream))
    print(Counter((r["tag"], r["label"], r["base"], r["score"]) for r in rows))
    print("repeats", sum(r["repeated"] for r in rows))
