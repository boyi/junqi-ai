"""Change the suspected engineer's rank and replay both seats to the end."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from scripts import rail_check as check
from scripts.rail_eval import pe, rail
from scripts.route_variants import Resume, public

CASES = ((5, 81), (47, 233), (70, 48), (84, 72), (116, 68), (160, 92))


def restore(version, own, first, h, seat):
    player = pe.Player(pe.controller(version), "joint", strategy=rail)
    events = [list(reverse(e)) for e in h] if seat else h
    state = None
    for t in range(first, len(h), 2):
        m, state = player.step(
            own[::-1] if seat else own, seat, first ^ seat, events[:t], state
        )
        if player.change or tuple(events[t][1:3]) != m:
            raise ValueError("different policy before decision")
    return state


@torch.no_grad()
def jobs(source):
    rows, version = pe.arena.rows(source, "132")
    for i, ply in CASES:
        row = rows[i - 1]
        h = row["events"][: ply - 1]
        first = row["first"]
        own = private_setup(row["board"], 0)
        v = reconstruct(own, 0, first, h)
        old = tuple(row["events"][ply - 1][1:3])
        c = rail.propose(pe.controller(version).actor, v, old)
        if not c or len(c.signals) != 1 or not c.accept("joint"):
            raise ValueError("missing trigger")
        states = [restore(version, own, first, h, s) for s in (0, 1)]
        k = c.signals[0].source
        for rank in sorted(check.ck.position(v).known[k]):
            yield i, version, first, states, c, rank, check.sample(v, k, rank)


def branch(version, first, states, c, b, mode):
    h = public(c.root)
    t = len(h)
    pair = []
    for seat, state in enumerate(states):
        player = pe.controller(version)
        if mode == "joint":
            player = pe.Player(player, mode, strategy=rail)
        line, score = pe.arena.play(Resume(player, state, t), b, first, seat, prefix=h)
        change = getattr(player, "change", None)
        if (
            line[:t] != h
            or score != pe.arena.result(b, first, line)
            or tuple(line[t][1:3]) != (c.old if mode == "base" else c.move)
            or (
                mode == "joint" and (change != c or (score == 0 and len(line) <= t + 4))
            )
        ):
            raise ValueError("different view, decision or outcome")
        pair.append((line[t:], score, getattr(player, "follow", None)))
    if pair[0] != pair[1]:
        raise ValueError("different seats")
    suffix, score, follow = pair[0]
    return {"suffix": suffix, "score": score, "follow": follow}


@torch.no_grad()
def compare(job):
    i, version, first, states, c, rank, b = job
    return {
        "game": i,
        "rank": rank,
        **{m: branch(version, first, states, c, b, m) for m in ("base", "joint")},
    }


def run(source, output, workers):
    pe.arena.search.setup()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=pe.arena.search.setup) as pool,
    ):
        for d in pool.map(compare, jobs(source)):
            print(json.dumps(d), file=f, flush=True)
            print(
                d["game"],
                d["rank"],
                d["base"]["score"],
                d["joint"]["score"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
