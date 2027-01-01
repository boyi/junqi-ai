"""Offline matched-position audit. Keep each player's own history and plans intact."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from zlib import crc32

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import advance140, balanced, tree
from junqi.search import opening_vote as vote
from junqi.search.evidence import Evidence
from scripts import early_report, reflection_report
from scripts import reexposure_games as games


def signature(mem):
    """Not a policy cache key. Event order may contain meaningful information."""
    ev = Evidence(mem.history)
    return (
        mem.board.copy(),
        mem.moved.copy(),
        mem.turn,
        mem.quiet,
        ev.at,
        ev.options,
        ev.kills,
        ev.steps,
        any(e[-2] >= 0 for e in mem.history),
    )


def rejoin(own, f, left, right):
    a, b = (Memory(own, 0, f) for _ in range(2))
    hits = []
    for k, (x, y) in enumerate(zip(left, right)):
        if k > f + 32:
            break
        if k > f and signature(a) == signature(b):
            hits.append(k)
            if x[:3] != y[:3]:
                return hits, k
        a.push(x)
        b.push(y)
    return hits, None


def plan(base, own, side, f, h, fork):
    state = None
    for k, e in enumerate(h):
        if e[0] != side:
            continue
        m, state = base.step(own, side, f, h[:k], state)
        if k == fork:
            if state != advance140.State():
                raise ValueError("unexpected opening commitment")
        elif m != tuple(e[1:3]):
            raise ValueError("different continuation")
    return state


def prefix(v):
    return str((v.board, v.history))[:-1].encode()


def stream(v, anchor, counts, name):
    real = prefix(v)

    def coupled(data):
        if data.startswith(real):
            counts[name] += 1
            data = anchor + data[len(real) :]
        return crc32(data)

    return coupled


def probe(base, args, pending, v, anchor, sources):
    # Single-process diagnostic only. Change only the root's random input, never
    # the evidence, legal actions, posterior, policy inputs, or simulated games.
    counts = Counter()
    with ExitStack() as context:
        for name, module in (("tree", tree), ("balanced", balanced)):
            if name in sources:
                context.enter_context(
                    patch.object(module, "crc32", stream(v, anchor, counts, name))
                )
        move, _ = base.step(*args, pending)
    return move, dict(counts)


def node(base, b, f, h, k, fork):
    s = h[k][0]
    own = private_setup(b, s)
    args = (own, s, f, h[:k])
    pending = plan(base, *args, fork)
    v = reconstruct(*args)
    mem = Memory(own, s, f)
    for e in h[:k]:
        mem.push(e)
    m = tuple(h[k][1:3])
    if base.step(*args, pending)[0] != m:
        raise ValueError("not the recorded move")
    prior = neural_prior(base.actor, v)
    trace = vote.trace(base.actor, v, prior, require_final=False)
    log = {
        "m": m,
        "free": pending in (None, advance140.State()),
        "prior": rotate(v.actions[prior.index(max(prior))], s),
        "stages": [rotate(a, s) for a in trace[0].moves()] if trace else None,
    }
    return args, pending, v, signature(mem), prior, log


@torch.no_grad()
def inspect(base, g, r):
    b, f, h = g["board"], g["first"], g["events"]
    hits, k = rejoin(private_setup(b, 0), f, h, r["line"])
    if not hits:
        return None
    out = {
        "key": r["key"],
        "hits": hits,
        "k": k,
        "base": g["score"],
        "other": r["score"],
    }
    if k is None:
        return out
    a, c = nodes = [node(base, b, f, line, k, f) for line in (h, r["line"])]
    if a[3] != c[3] or a[2].actions != c[2].actions:
        return dict(out, acting_view_different=True)
    out.update(
        actor=h[k][0],
        left=a[-1],
        right=c[-1],
        prior_gap=max(abs(x - y) for x, y in zip(a[4], c[4], strict=True)),
    )
    crossed = {}
    for j, which in enumerate((("tree",), ("balanced",), ("tree", "balanced"))):
        crossed[str(j)] = [
            probe(base, args, state, v, prefix(nodes[1 - i][2]), which)
            for i, (args, state, v, *_) in enumerate(nodes)
        ]
    out["swapped"] = crossed
    return out


def audit(control, trial):
    base = games.ev.web.player
    out = []
    with trial.open() as t:
        for g, r in zip(early_report.roles(control), map(json.loads, t), strict=True):
            row = reflection_report.audit(g, r, set())
            if "moves" in row:
                item = inspect(base, g, r)
                if item is not None:
                    out.append(item)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("trial", type=Path)
    a = p.parse_args()
    games.ev.web.setup()
    for row in audit(a.control, a.trial):
        print(json.dumps(row, separators=(",", ":")))
