"""Keep only private positions, stopping at the first rescue offer in a game."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import margin
from scripts import margin_games as schedule

games = schedule.games
ev = games.ev


def controls(paths, fresh):
    if fresh:
        yield from games.source(paths, True, schedule.TEST)
        return
    if len(paths) != 9:
        raise ValueError("expected nine blocks of controls")
    yield from games.source(paths[:7], False)
    yield from games.source(paths[7:8], True)
    yield from games.source(paths[8:], True, schedule.data.TEST)


def first_offer(actor, own, f, h):
    mem = Memory(own, 0, f)
    back = Memory(own[::-1], 1, f ^ 1)
    for t, e in enumerate(h):
        if t >= 8 and not e[0] and not mem.board[e[2]]:
            v = mem.decision()
            if v != back.decision():
                raise ValueError("different seats")
            q = margin.propose(actor, v, tuple(e[1:3]))
            if q:
                return {
                    "own": own,
                    "first": f,
                    "prefix": h[:t],
                    "old": list(q.old),
                    "new": list(q.new),
                }
        mem.push(e)
        back.push(reverse(e))


def scan(g):
    own = private_setup(g["board"], 0)
    offer = first_offer(ev.web.player.actor, own, g["first"], g["events"])
    return {"group": g["group"], "game": g["game"], "offer": offer}


def run(output, paths, workers, fresh):
    print("layouts", schedule.layouts(), flush=True)
    seen = 0
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for n, r in enumerate(pool.map(scan, controls(paths, fresh), chunksize=4), 1):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            seen += int(bool(r["offer"]))
            if n % 64 == 0:
                print(n, seen, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fresh", action="store_true")
    run(**vars(p.parse_args()))
