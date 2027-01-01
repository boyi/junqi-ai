"""Force one quiet choice at a masked fork. Follow both arms to a 140 vs 140 result."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, paired_reserve, pursuit_trap
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged

DRAWS = 12
SEED = 16401


def cases():
    p = Path(__file__).resolve().parents[1] / "tests/cost_forks.json"
    return json.loads(p.read_text())


def inputs(row):
    return [0] * 30 + row["own"], 0, row["first"], row["h"]


class Resume:
    """Replay only the prefix and fixed first choice. Both policies restart without plans."""

    def __init__(self, player, prefix, move):
        self.player = player
        self.actions = [rotate(tuple(e[1:3]), e[0]) for e in prefix] + [move]

    def step(self, own, seat, first, events, pending):
        t = len(events)
        if t < len(self.actions):
            return rotate(self.actions[t], seat), None
        return self.player.step(own, seat, first, events, pending)


def play(base, b, f, h, m):
    # games.verified rotates the entire board, including the recorded prefix.
    def make():
        return Resume(base, h, m), Resume(base, h, m)

    line, y, *_ = games.verified(b, f, make)
    if line[: len(h)] != h or tuple(line[len(h)][1:3]) != m:
        raise ValueError("wrong forced move")
    return line[len(h) :], y


def probe(base, v, row, b):
    _, _, f, h = inputs(row)
    arms = []
    for agent, key in ((base, "old"), (pursuit_trap.Combined(base), "new")):
        m = tuple(row[key])
        for args in unchanged(v, b, f, h):
            action, z = agent.step(*args)
            if (rotate(action, args[1]), z) != (m, advance140.State()):
                raise ValueError("different root or pending plan")
        line, y = play(base, b, f, h, m)
        arms.append(
            {
                "score": y,
                "length": len(line),
                "reply": line[1] if len(line) > 1 else None,
                "last": line[-1],
            }
        )
    return arms


@torch.no_grad()
def run(job):
    key, index = job
    row = cases()[key]
    v = reconstruct(*inputs(row))
    base = games.ev.web.player
    b = paired_reserve.sample(base.actor, base.base.nets, v, seed=SEED, count=DRAWS)[
        index
    ]
    return {"case": key, "index": index, "arms": probe(base, v, row, b)}


def jobs():
    for k in cases():
        for i in range(DRAWS):
            yield k, i


def report(path):
    totals = {k: Counter() for k in cases()}
    with path.open() as src:
        for job, row in zip(jobs(), map(json.loads, src), strict=True):
            if job != (row["case"], row["index"]):
                raise ValueError("wrong pair")
            c = totals[row["case"]]
            for label, arm in zip(("old", "new"), row["arms"], strict=True):
                c[label] += arm["score"]
                r = arm["reply"]
                c[label + "_trade"] += bool(r and r[3] == 3)
                c[label + "_flag"] += arm["last"][0] == 0 and arm["last"][3] == 4
    for k, c in totals.items():
        print(k, dict(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not args.report:
        games.write(args.output, args.workers, run, jobs())
    report(args.output)
