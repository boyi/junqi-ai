"""Compare one tactical adjustment with the exact original continuation."""

import argparse
from functools import lru_cache, partial
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.models import strike
from junqi.search import advance140
from junqi.search import strike as policy
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import strike_rows


@lru_cache(maxsize=1)
def model():
    return strike.Model.load()


def offers(search, weights, own, f, h, elsewhere=False):
    # Ignore pending plans for this screen, so that no possible first change is missed.
    mem = Memory(own, 0, f)
    for k, e in enumerate(h[: strike.LIMIT]):
        s, i, j, *_ = e
        if not s and mem.board[i] == 10 and mem.board[j] == -13:
            v = mem.decision()
            alt = policy.alternative(search, weights, v, (i, j), elsewhere)
            if alt:
                yield k, alt[0], alt[1]
        mem.push(e)


def audit(player, own, f, h, possible):
    # Check both admitted and rejected opportunities against the player's plans.
    pending = None
    at = {k: (a, kind) for k, a, kind in possible}
    for k, e in enumerate(h[: strike.LIMIT]):
        if e[0]:
            continue
        prefix = h[:k]
        move, post = player.step(own, 0, f, prefix, pending)
        if k in at:
            v = reconstruct(own, 0, f, prefix)
            base = (pending or policy.State()).base
            original, after = player.base.step(own, 0, f, prefix, base)
            inputs = list(match.test_views(v, f, prefix))
            if len(inputs) != 2:
                raise ValueError("incomplete seat check")
            match.verify_choice(player, inputs, pending, (move, post))
            match.verify_choice(player.base, inputs, base, (original, after))
            if original != tuple(e[1:3]):
                raise ValueError("control decision changed")
            if base == after == advance140.State():
                a, kind = at[k]
                if move != a or post != policy.State(after, True):
                    raise ValueError("wrong replacement")
                return k, kind
        if move != tuple(e[1:3]) or post.changed:
            raise ValueError("missed intervention")
        pending = post


@torch.no_grad()
def run(g, elsewhere=False):
    base = games.ev.web.player
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    row = {
        "key": [g[k] for k in ("group", "game", "side", "first")],
        "base": g["score"],
        "score": g["score"],
    }
    if elsewhere:
        row["elsewhere"] = True
    proposals = list(offers(base.actor.search, model(), own, f, h, elsewhere))
    if not proposals:
        return row
    candidate = policy.Player(base, model(), elsewhere)
    shift = audit(candidate, own, f, h, proposals)
    if not shift:
        return dict(row, blocked=True)
    k, kind = shift
    line, y, *_ = games.verified(b, f, lambda: (candidate, base))
    expected = next(move for pos, move, _ in proposals if pos == k)
    if line[:k] != h[:k] or tuple(line[k][1:3]) != expected:
        raise ValueError("different intervention")
    return dict(row, ply=k, kind=kind, suffix=line[k:], score=y)


def roles(paths, split):
    for g in strike_rows.source(paths, split):
        for s in (0, 1):
            yield match.role(g, s)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=strike_rows.SPLITS)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--elsewhere", action="store_true")
    a = p.parse_args()
    games.write(
        a.output,
        a.workers,
        partial(run, elsewhere=a.elsewhere),
        roles(a.paths, a.split),
    )
