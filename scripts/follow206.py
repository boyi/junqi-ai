"""Compare the actual contingent defence with simply taking the same shot."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import rotate
from junqi.search import press206 as p
from scripts import strata206
from scripts.fresh198 import games, player
from scripts.save_worlds import Prefix


class Follow:
    def __init__(self, at, old):
        self.at = at
        self.old = old
        self.bot = p.Player(p.tempo205.Player(player()))

    def step(self, own, seat, f, h, state):
        if len(h) != self.at:
            return self.bot.step(own, seat, f, h, state)
        v = p.reconstruct(own, seat, f, h)
        r = p.choose(v, self.old)
        if not r or not r.conditional:
            raise ValueError("missing conditional offer")
        guard = p.mine_guard.Pending(p.State(), v, r.move, 2)
        return rotate(r.move, seat), p.OnCapture(guard)


def trial(item):
    (key, w, b, f, h), ref = item
    n = key[0]
    old, shot = strata206.CASES[n][1]
    if ref["key"] != list(key) or ref["weight"] != w:
        raise ValueError("different reference")

    def make():
        return Prefix(Follow(len(h), old), h, 0), Prefix(player(), h, 1)

    line, y, *_ = games.verified(b, f, make)
    k = len(h)
    if line[:k] != h or line[k][1:3] != list(shot):
        raise ValueError("different attack")
    reference = ref["results"][-1]
    free = h + reference["tail"]
    if (
        free[: k + 1] != line[: k + 1]
        or games.ev.arena.result(b, f, free) != reference["score"]
    ):
        raise ValueError("wrong control")
    return {
        "key": key,
        "w": w,
        "y": y,
        "before": reference["score"],
        "same": line == free,
        "tail": line[k:],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with args.source.open() as stream:
        jobs = [
            (j, r)
            for j, r in zip(strata206.jobs(), map(json.loads, stream), strict=True)
            if j[0][0] != 23
        ]
    games.write(args.out, args.workers, trial, jobs)
    rows = list(map(json.loads, args.out.read_text().splitlines()))
    for n in (2, 12):
        group = [r for r in rows if r["key"][0] == n]
        print(
            n,
            Counter((r["before"], r["y"]) for r in group),
            sum(r["same"] for r in group),
            sum(r["w"] * r["y"] for r in group) / sum(r["w"] for r in group),
        )
