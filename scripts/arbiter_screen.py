"""Enumerate a superset of interventions using the control player's view."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, bucket, private_setup
from junqi.search import trade_arbiter as policy
from scripts import arbiter_games as games
from scripts import rank_mine

ev = games.ev


def source(paths, fresh):
    if fresh:
        if len(paths) != 1:
            raise ValueError("expected a new control file")
        groups = games.EXTRA if fresh == "extra" else games.NEW
    else:
        if len(paths) != 5:
            raise ValueError("expected five control files")
        yield from rank_mine.source(paths[:4], "past")
        groups = games.controls.FRESH
    with paths[-1].open() as src:
        for job, g in zip(
            games.archive.prev.schedule(groups), map(json.loads, src), strict=True
        ):
            b, f = g["board"], g["first"]
            if (
                job != (g["group"], g["game"], b, f)
                or bucket(b[30:]) != 9
                or bucket([-x for x in b[:30][::-1]]) != 9
                or ev.arena.result(b, f, g["events"]) != g["score"]
            ):
                raise ValueError("different schedule or terminal score")
            yield g


def setup(weights):
    global player
    ev.web.setup()
    models = json.loads(weights.read_text())
    base = ev.web.player
    if base.actor.search.advantage != policy.monotone.validate(
        models["ridge"], "ridge"
    ):
        raise ValueError("control changed")
    player = policy.Player(base, models["net"])


def positions(own, f, events):
    a, b = Memory(own, 0, f), Memory(own[::-1], 1, 1 - f)
    for t, e in enumerate(events):
        if not e[0] and a.board[e[2]] == -13 and a.quiet < 24:
            v = a.decision()
            if v != b.decision():
                raise ValueError("changed private input")
            # Only the control's already selected move. No battle result or next event.
            yield t, v, tuple(e[1:3])
        a.push(e)
        b.push(reverse(e))


@torch.no_grad()
def screen(g):
    own = private_setup(g["board"], 0)
    rows = []
    for t, v, old in positions(own, g["first"], g["events"]):
        if policy.opportunity(v, old):
            start = perf_counter()
            q = player.inspect(v, old)
            rows.append(
                {
                    "at": t,
                    "offer": asdict(q) if q else None,
                    "ms": round((perf_counter() - start) * 1000, 3),
                }
            )
    return {"group": g["group"], "game": g["game"], "base": g["score"], "rows": rows}


def run(weights, output, paths, workers, fresh):
    print("layouts", games.layouts(), flush=True)
    k = 0
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(weights,)) as pool,
    ):
        for n, r in enumerate(pool.map(screen, source(paths, fresh)), 1):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            k += sum(bool(x["offer"]) for x in r["rows"])
            if not n % 128:
                print(n, k, flush=True)
    print("done", n, k)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--fresh", action="store_true")
    subset.add_argument("--extra", action="store_const", dest="fresh", const="extra")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
