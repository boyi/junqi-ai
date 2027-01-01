"""First trade opportunities archived in 153. Change this one decision only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.search.advance140 import State
from scripts import exchange_eval
from scripts import rank_audit as audit
from scripts import rank_games as games


class Once:
    def __init__(self, n):
        self.actor = games.ev.web.player.actor
        self.n = n

    def step(self, own, seat, first, h, state):
        p = games.candidate if len(h) == self.n else games.ev.web.player
        return p.step(own, seat, first, h, state)


def examples(paths, offers, fresh):
    with offers.open() as src:
        for g, r in zip(
            exchange_eval.source(paths, fresh), map(json.loads, src), strict=True
        ):
            if (g["group"], g["game"], g["score"]) != (
                r["group"],
                r["game"],
                r["base"],
            ):
                raise ValueError("archive out of order")
            if "at" in r:
                t = r["at"]
                if g["events"][t][0] or g["events"][t][1:3] != r["offer"]["old"]:
                    raise ValueError("wrong recorded attack")
                yield g, t


@torch.no_grad()
def compare(item):
    g, t = item
    b, f = g["board"], g["first"]
    h = g["events"]
    prefix = h[:t]
    own = private_setup(b, 0)
    arms, count = audit.compare(own, f, prefix, resume=False)
    (old, s), (new, post) = arms
    if s != State() or list(old) != h[t][1:3]:
        raise ValueError("not a blank 153 opportunity")
    y = g["score"]
    if old != new or s != post:
        player = Once(t)
        line, y = games.ev.arena.play(player, b, f, 0, prefix=prefix)
        if (
            games.ev.arena.play(player, b, f, 1, prefix=prefix) != (line, y)
            or games.ev.arena.result(b, f, line) != y
            or line[t][1:3] != list(new)
        ):
            raise ValueError("wrong continuation")
    return {
        "group": g["group"],
        "game": g["game"],
        "at": t,
        "moves": [old, new],
        "unique": count,
        "contact": h[t][3],
        "scores": [g["score"], y],
    }


def run(weights, offers, output, paths, part, workers):
    kind = {"history": False, "fresh": True, "extra": "fallback"}[part]
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=games.setup, initargs=(weights, "net")
        ) as pool,
    ):
        n = 0
        for n, r in enumerate(pool.map(compare, examples(paths, offers, kind)), 1):
            print(json.dumps(r), file=out, flush=True)
            if r["moves"][0] != r["moves"][1]:
                print(r, flush=True)
        print(n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("weights", "offers", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--part", choices=("history", "fresh", "extra"), required=True)
    run(**vars(p.parse_args()))
