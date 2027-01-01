"""At the discovery position compare every bomb move and vary the opponent's reply."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts.branch_rail import after, ev
from scripts.screen_eval import DISCOVERY, find


def position(source):
    g, i = DISCOVERY
    job = next(j for j in ev.data.jobs([], [(g, str(source))]) if j[1] == i)
    r = job[2]
    b, f = r["board"], r["first"]
    h, y = ev.baseline(r, None)
    own = private_setup(b, 0)
    t, q = find(ev.web.player.actor, own, f, h)
    old = tuple(h[t][1:3])
    if t != 27 or y != 0 or old != (41, 36) or q.move != (41, 46):
        raise ValueError("discovery position changed")
    return b, f, h[:t], old, q.move


def jobs(source):
    b, f, h, old, new = position(source)
    outer = reconstruct(private_setup(b, 0), 0, f, h)
    for m in outer.actions:
        if outer.board[m[0]] != 10:
            continue
        p = after(b, f, h, m)
        yield b, f, p, m, None
        if m in (old, new):
            opp = reconstruct(private_setup(b, 1), 1, f, p)
            for a in opp.actions:
                yield b, f, p, m, rotate(a, 1)


def play(job):
    b, f, h, m, a = job
    p = after(b, f, h, a) if a else h
    player = ev.web.player
    line, y = ev.arena.play(player, b, f, 0, prefix=p)
    if (
        ev.arena.play(player, b, f, 1, prefix=p) != (line, y)
        or line[: len(p)] != p
        or ev.arena.result(b, f, line) != y
    ):
        raise ValueError("inconsistent referee or seats")
    return {"move": m, "reply": a, "score": y, "tail": line[len(h) :]}


def run(source, output, workers):
    ev.web.setup()
    scores = defaultdict(dict)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for r in pool.map(play, jobs(source)):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            scores[r["move"]][r["reply"]] = r
    for m, table in scores.items():
        live = table.pop(None)
        print(
            m,
            live["score"],
            28 + len(live["tail"]),
            Counter(r["score"] for r in table.values()),
        )
        if table and table[tuple(live["tail"][0][1:3])]["tail"] != live["tail"]:
            raise ValueError("natural reply did not reproduce")
    left, right = scores[(41, 36)], scores[(41, 46)]
    common = left.keys() & right.keys()
    print(
        "common",
        len(common),
        Counter((left[a]["score"], right[a]["score"]) for a in common),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
