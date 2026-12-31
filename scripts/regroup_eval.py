"""Evaluate first-offer policies on the same two possible complete trajectories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.envs.game import replay
from junqi.models.regroup import OPENING, restore, switch
from scripts import regroup_games as games
from scripts.formation_eval import opening_losses
from scripts.reserve_arena import ci

MODES = ("always", "staged", "learned", "combined")
MODEL = Path("configs/regroup125.json")


def metrics(row):
    replay(row)
    b = row["initial"].copy()
    repeats = 0
    for t, (p, i, j, o, *_) in enumerate(row["events"][:OPENING]):
        if (
            not p
            and b[i] == 10
            and o == 0
            and t >= 2
            and row["events"][t - 2][2:4] == [i, 0]
        ):
            repeats += 1
        if o != 2:
            b[j] = 0 if o == 3 else b[i]
        b[i] = 0
    _, low, active = opening_losses(row["initial"], row["events"])
    return [games.arena.points(row), repeats, low, active]


def batch(group):
    rows = []
    for k, ((a, b, d), (c, e, f)) in enumerate(
        zip(games.play(group, 0), games.play(group, 1), strict=True)
    ):
        games.arena.verify(a, c)
        games.arena.verify(b, e)
        if d != f:
            raise ValueError("rotated observation changed")
        n, families, board = group[k // 2]
        rows.append(
            {
                "n": n,
                "first": a["first"],
                "families": families,
                "setup": games.arena.fingerprint(board),
                "case": d,
                "outcomes": [metrics(a), metrics(b)],
            }
        )
    return rows


def validate(rows):
    if not rows or len(rows) % 2:
        raise ValueError("incomplete pairs")
    seen = set()
    for n, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        if (
            (a["n"], b["n"], a["first"], b["first"]) != (n, n, 0, 1)
            or a["setup"] != b["setup"]
            or a["setup"] in seen
        ):
            raise ValueError("wrong pair")
        seen.add(a["setup"])


def report(rows, net, *, searched=False):
    if not searched:
        validate(rows)
    rng = np.random.default_rng(12505)

    def outcomes(r):
        return [[r["score"]], [r["after"]]] if searched else r["outcomes"]

    table = np.array([outcomes(r) for r in rows])
    ref = table[:, 0, 0]
    for mode in ("base", *MODES):
        use = [
            int(mode != "base" and bool(d) and switch(mode, net, d["x"], d["staged"]))
            for d in (r.get("case") for r in rows)
        ]
        chosen = table[np.arange(len(rows)), use]
        scores = chosen[:, 0]
        diff = scores - ref
        print(
            mode,
            sum(use),
            [int((scores == s).sum()) for s in (1, 0.5, 0)],
            float(scores.mean()),
            chosen.sum(0).tolist(),
            int((diff > 0).sum()),
            int((diff < 0).sum()),
            float(diff.mean()),
            None if searched else ci(diff, rng),
            flush=True,
        )


def run(output, split, count, seed, workers, summary=None):
    if summary:
        with output.open() as f:
            rows = list(map(json.loads, f))
        report(
            rows, restore(json.loads(MODEL.read_text())), searched=summary == "searched"
        )
        return
    rows = []
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=games.arena.setup) as pool,
    ):
        for block in pool.map(batch, games.arena.blocks(split, count, seed)):
            rows.extend(block)
            for row in block:
                print(json.dumps(row, separators=(",", ":")), file=out)
            out.flush()
            if len(rows) == 64 or len(rows) % 512 == 0:
                print(len(rows), flush=True)
    report(rows, restore(json.loads(MODEL.read_text())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--count", type=int, default=8192)
    p.add_argument("--seed", type=int, default=12504)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--summary", choices=("fast", "searched"))
    run(**vars(p.parse_args()))
