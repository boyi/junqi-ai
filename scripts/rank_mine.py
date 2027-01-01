"""Mine late counterfactuals. Freeze both moves and their features before labelling."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import BASES, Memory, private_setup
from junqi.search import advantage
from junqi.search.decline_trade import uncertain
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import rank_controls as controls

ev = controls.ev


def positions(own, side, first, h):
    """At most one public opportunity per mover count, per side, in time order."""
    a = Memory(own, side, first)
    seen = set()
    for e in h:
        # Memory always encodes own ranks as positive, even in the north.
        n = mobile(a.board, 0)
        if a.turn == side and a.quiet < 24 and 2 <= n <= 6 and n not in seen:
            v = a.decision()
            if any(v.board[j] == -13 and v.board[i] != 10 for i, j in v.actions):
                ranks = supported(Evidence(v.history))
                if any(
                    j in ranks and uncertain(v.board[i], ranks[j]) for i, j in v.actions
                ):
                    seen.add(n)
                    yield n, v
        a.push(e)


def context(actor, v):
    """Intercept the input of the frozen comparator. Only used in a single-threaded worker."""
    saved = []
    prior = advantage.reconsider

    def observe(a, u, e, p, g, dist, *args, **kwargs):
        if u == v and not saved:
            saved.append((e, p, g, dist.copy()))
        return prior(a, u, e, p, g, dist, *args, **kwargs)

    with patch.object(advantage, "reconsider", observe):
        probabilities(actor, v)
    return saved[0] if saved else None


def select(actor, v, data):
    if not data:
        return None
    e, p, g, dist = data
    if g.danger or g.forced or g.probes:
        return None
    risk = advantage.choices(v, guard=g)
    pool = [m for m in v.actions if m in risk and m in g.allowed and m[1] not in BASES]
    attacks = [
        (i, j) for i, j in pool if j in g.known and uncertain(v.board[i], g.known[j])
    ]
    quiet = [m for m in pool if not v.board[m[1]] and m not in g.hangs]
    if not attacks or not quiet:
        return None
    prior = neural_prior(actor, v)

    def key(m):
        i = v.actions.index(m)
        return dist[i], prior[i]

    hit = max(attacks, key=key)
    wait = max(quiet, key=key)
    moves = tuple(sorted((wait, hit), key=key, reverse=True))
    x = advantage.features(actor, v, e, p, dist, moves)
    check = advantage.features(actor, v, e, p, dist, moves, advantage.CHECK)
    if x is None or check is None:
        return None
    return {
        "actions": moves,
        "attack": moves.index(hit),
        "x": x,
        "check": check,
        "natural": advantage.shortlist(v, g, dist) == moves,
    }


def score(actor, b, v, pair):
    sims = []
    for m in pair:
        s = Simulation(b, v.history)
        if s.decision() != v:
            raise ValueError("changed observation")
        s.move(m)
        for _ in range(2):
            if s.game.is_terminal():
                break
            u = s.decision()
            dist = probabilities(actor, u)
            s.move(u.actions[dist.index(max(dist))])
        sims.append(s)
    return finish(actor, sims)


@torch.no_grad()
def mine(g):
    actor = ev.web.player.actor
    b, f = g["board"], g["first"]
    rows = []
    for side in (0, 1):
        for n, v in positions(private_setup(b, side), side, f, g["events"]):
            r = select(actor, v, context(actor, v))
            if r:
                canonical = [-x for x in b[::-1]] if side else b
                y = score(actor, canonical, v, r["actions"])
                rows.append(
                    dict(
                        r,
                        group=g["group"],
                        game=g["game"],
                        side=side,
                        at=len(v.history),
                        movers=n,
                        scores=y,
                    )
                )
    return rows


def source(paths, part):
    if part == "train":
        if len(paths) != 1:
            raise ValueError("expected 151 archive")
        groups = controls.archive.games.GROUPS["train"]
        with paths[0].open() as f:
            for expected, g in zip(
                controls.archive.prev.schedule(groups),
                (x for x in map(json.loads, f) if x["group"] in groups),
                strict=True,
            ):
                b, t = g["board"], g["first"]
                if (
                    expected != (g["group"], g["game"], b, t)
                    or ev.arena.result(b, t, g["events"]) != g["score"]
                ):
                    raise ValueError("wrong training game")
                yield g
    else:
        from scripts.exchange_eval import source as verified

        if len(paths) != 4:
            raise ValueError("expected four historical archives")
        yield from verified(paths[:2], False)
        yield from verified(paths[2:3], True)
        yield from verified(paths[3:], "fallback")


def run(paths, output, part, workers):
    print("layouts", controls.layouts(), flush=True)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        count = 0
        for n, rows in enumerate(pool.map(mine, source(paths, part)), 1):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
                count += 1
            if n % 128 == 0:
                print(n, count, flush=True)
        print("done", n, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("train", "past"))
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
