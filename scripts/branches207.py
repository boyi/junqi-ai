"""Counterfactual continuations of the first two changed development scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import rotate
from junqi.models.flag_signal import draws
from junqi.search import race207 as rule
from scripts import archive204, duel207, fresh202, fresh204, fresh206
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix

# Only the referee uses these development examples. Coordinates are canonical.
CASES = {
    (4, 1, 0): (58, (36, 32), (59, 54)),
    (6, 0, 0): (45, (21, 15), (46, 50)),
}


def examples(source, models):
    nets = duel207.load(models / "joint.pt")
    with source.open() as stream:
        for job, row in zip(
            fresh202.openings(fresh206.SEED), map(json.loads, stream), strict=True
        ):
            n, b, f = job
            h, y = row["events"], row["score"]
            if (row["block"], row["first"], y) != (
                n,
                f,
                games.ev.arena.result(b, f, h),
            ):
                raise ValueError("bad reference")
            key, army, t, line, _ = fresh204.perspective(job, h, y, 0)
            if key not in CASES:
                continue
            ply, old, new = CASES[key]
            k, v, m = next(
                s for s in archive204.decisions(army, t, line) if s[0] + 1 == ply
            )
            r = rule.choose(v, m, nets)
            if m != old or not r or r.move != new:
                raise ValueError("different reference choice")
            seen = set()
            for a in [army, *draws(v, 12, 20710 + ply)]:
                if tuple(a) in seen:
                    continue
                for args in unchanged(v, a, t, line[:k]):
                    if rule.choose(rule.reconstruct(*args), old, nets) != r:
                        raise ValueError("different private choice")
                seen.add(tuple(a))
                yield key, len(seen) - 1, a, t, line[:k]
                if len(seen) == 6:
                    break
            if len(seen) != 6:
                raise ValueError("not enough distinct openings")


class Decision:
    def __init__(self, start, move, cover):
        self.at = start
        self.move = move
        self.cover = cover

    def step(self, own, seat, f, h, pending):
        if len(h) != self.at:
            return player().step(own, seat, f, h, pending)
        v = rule.reconstruct(own, seat, f, h)
        if self.cover:
            if not rule.mine_guard.holds(rule.Defence(v), self.move, 3, 24000):
                raise ValueError("missing defence")
            pending = rule.mine_guard.Pending(rule.State(), v, self.move, 2)
        return rotate(self.move, seat), pending


def run(job):
    key, n, b, f, h = job
    results = []
    for cover, m in enumerate(CASES[key][1:]):

        def make(m=m, cover=cover):
            return Prefix(Decision(len(h), m, cover), h, 0), Prefix(player(), h, 1)

        line, y, *_ = games.verified(b, f, make)
        if line[: len(h)] != h or tuple(line[len(h)][1:3]) != m:
            raise ValueError("wrong first action")
        results.append({"score": y, "end": ending(b, f, line), "tail": line[len(h) :]})
    print(key, n, [r["score"] for r in results], flush=True)
    return {"key": key, "index": n, "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    todo = list(examples(args.source, args.models))
    if len(todo) != 6 * len(CASES):
        raise ValueError("incomplete examples")
    games.write(args.out, args.workers, run, todo)
    with args.out.open() as stream:
        rows = list(map(json.loads, stream))
    for key in CASES:
        print(
            key,
            Counter(
                tuple(r["score"] for r in row["results"])
                for row in rows
                if row["key"] == list(key)
            ),
        )
