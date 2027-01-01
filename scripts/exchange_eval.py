"""Play every potential deviation from the opening, once per physical seat."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import decline_trade as exchange
from junqi.search import paired_reserve
from scripts import active_eval as ev
from scripts import horizon_eval, horizon_games
from scripts.branch_audit import unchanged


def source(paths, fresh):
    groups = ("153",) if fresh else horizon_games.HISTORY + horizon_games.FRESH
    if fresh == "fallback":
        groups = ("153b",)
    data = (g for path in paths for g, _ in horizon_eval.rows(path))
    for expected, g in zip(horizon_games.prev.schedule(groups), data, strict=True):
        b, f = g["board"], g["first"]
        if expected != (g["group"], g["game"], b, f):
            raise ValueError("wrong schedule")
        if ev.arena.result(b, f, g["events"]) != g["score"]:
            raise ValueError("invalid terminal score")
        yield g


def screen(actor, own, f, line):
    """Ignore pending plans. A match in this superset requires a full rerun."""
    a, b = Memory(own, 0, f), Memory(own[::-1], 1, f ^ 1)
    for t, e in enumerate(line):
        if e[0] == 0 and a.board[e[2]] < 0:
            v = a.decision()
            if v != b.decision():
                raise ValueError("changed observation")
            if exchange.propose(actor, v, tuple(e[1:3])):
                return t
        a.push(e)
        b.push(reverse(e))
    return None


def audit(base, own, f, h, old, reach):
    v = reconstruct(own, 0, f, h)
    q = exchange.propose(base.actor, v, old, reach=reach)
    if not q:
        raise ValueError("missing proposal")
    boards = paired_reserve.sample(base.actor, base.base.nets, v)
    cost = exchange.cost(v, q)
    for b in boards:
        for args in unchanged(v, b, f, h):
            u = reconstruct(*args)
            if (
                exchange.propose(base.actor, u, old, reach=reach) != q
                or exchange.cost(u, q) != cost
            ):
                raise ValueError("decision changed after replacing unseen ranks")
    return q


@torch.no_grad()
def evaluate(g, *, reach=False):
    base = ev.web.player
    b, f = g["board"], g["first"]
    h, score = g["events"], g["score"]
    own = private_setup(b, 0)
    result = {"group": g["group"], "game": g["game"], "base": score, "score": score}
    start = screen(base.actor, own, f, h)
    if start is None:
        return result
    result["start"] = start
    player = exchange.player(base, reach=reach)
    line, y = ev.arena.play(player, b, f, 0)
    if (line, y) != ev.arena.play(player, b, f, 1) or ev.arena.result(b, f, line) != y:
        raise ValueError("different seats")
    if line == h:
        return result
    t = next(i for i, (a, z) in enumerate(zip(h, line)) if a != z)
    if t < start or h[t][0]:
        raise ValueError("missed an earlier change")
    q = audit(base, own, f, h[:t], tuple(h[t][1:3]), reach)
    if (
        list(q.move) != line[t][1:3]
        or min(ev.mobility(own, f, line, t), default=2) < 2
        or (len(line) <= t + 4 and y == 0)
    ):
        raise ValueError("defence commitment failed")
    result.update(at=t, offer=asdict(q), outcome=h[t][3], score=y, suffix=line[t:])
    return result


def run(paths, output, fresh, workers, reach):
    print(
        "layouts",
        horizon_games.layouts(("153b",) if fresh == "fallback" else ("153",)),
        flush=True,
    )
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for n, r in enumerate(
            pool.map(partial(evaluate, reach=reach), source(paths, fresh)), 1
        ):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            if "at" in r:
                print(
                    n,
                    r["group"],
                    r["game"],
                    r["at"],
                    r["offer"],
                    r["base"],
                    r["score"],
                    flush=True,
                )
        print(n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--reach", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument(
        "--fallback", dest="fresh", action="store_const", const="fallback"
    )
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
