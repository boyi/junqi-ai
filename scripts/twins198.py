"""Matched 2x2 counterfactuals for the F4/J2 attack, with the same public prefix."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

from junqi.envs.game import private_setup, reconstruct
from junqi.search import relay_pair
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from scripts import forks198, fresh198
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix


def example(number):
    data = Path(__file__).resolve().parents[1] / "tests/public198.json"
    r = json.loads(data.read_text())[str(number)]
    _, _, b, f = list(fresh198.openings())[number - 1]
    b, f, _ = games.orient(b, f, [], r["seat"])
    h = r["events"]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    list(unchanged(v, b, f, h))
    return v, b, f, h, tuple(r["old"])


def jobs():
    v, _, f, h, old = example(60)
    e = Evidence(v.history, stable_sampling=True)
    x, y = e.at[28], e.at[46]
    rng = Random(4506198)
    seen = set()
    sampler = Sampler(e, [[1] * 12] * 25)
    for i, (strong, weak) in enumerate(product(range(6, 10), (4, 5))):
        # F5 and D5 have not moved. Both can legally hold the swapped ranks.
        fixed = {x: 1, y: strong, 29: 2 + i % 5, 19: weak}
        assignment = sampler.draw(rng, fixed=fixed)
        for eng, high in product((True, False), repeat=2):
            b = opening(v)
            for t, rank in assignment.items():
                b[t] = -rank
            if not eng:
                b[x], b[29] = b[29], b[x]
            if not high:
                b[y], b[19] = b[19], b[y]
            if tuple(b) in seen:
                raise ValueError("repeated world")
            seen.add(tuple(b))
            list(unchanged(v, b, f, h))
            yield (i, eng, high), b, f, h, old


class Once(relay_pair.Player):
    """Only change the root decision and honour the resulting defence."""

    def step(self, own, seat, first, h, pending=None):
        if len(h) == 10:
            return super().step(own, seat, first, h, pending)
        return self.base.step(own, seat, first, h, pending)


def run(job):
    key, b, f, h, old = job
    row = {"key": key}
    for name, move in (("old", old), ("new", (34, 10))):

        def make(name=name):
            p = player() if name == "old" else Once(player())
            return Prefix(p, h, 0), Prefix(player(), h, 1)

        line, y, *_ = games.verified(b, f, make)
        if line[: len(h)] != h or line[len(h)][:3] != [0, *move]:
            raise ValueError("unexpected prefix or decision")
        row[name] = {
            "score": y,
            "end": ending(b, f, line),
            "tail": line[len(h) :],
        }
    return row


def decoy(job):
    """Post-hoc diagnostic only. Do not expose the branch result to the player."""
    key, b, f, h, old = job
    trial = next(j for j in forks198.jobs((b, f, h, old)) if j[4] == (34, 40))
    r = forks198.run(trial)
    return {"key": key, "taken": r["tail"][1][:4] == [1, 46, 40, 1], **r}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--decoy", action="store_true")
    a = p.parse_args()
    games.write(a.output, a.workers, decoy if a.decoy else run, list(jobs()))
    with a.output.open() as src:
        rows = list(map(json.loads, src))
    if a.decoy:
        for taken in (True, False):
            scores = [r["score"] for r in rows if r["taken"] == taken]
            print("taken", taken, "games", len(scores), "points", sum(scores))
        raise SystemExit
    for flags in product((True, False), repeat=2):
        results = [
            (r["old"]["score"], r["new"]["score"])
            for r in rows
            if tuple(r["key"][1:]) == flags
        ]
        print(flags, results, [sum(c) for c in zip(*results)])
