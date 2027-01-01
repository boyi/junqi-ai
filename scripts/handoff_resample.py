"""Post-hoc stress test for every score reversal in the 163 / 163b follow-up pilot."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, handoff, handoff_follow, paired_reserve
from scripts import cost_stress, cost_trial, handoff_continue
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged

COUNT = 12
SEED = 16781
CASES = (("163", 65, 0), ("163b", 20, 1), ("163b", 57, 1), ("163b", 115, 0))


def jobs(paths, trials, reactions):
    keys = []
    with reactions.open() as f:
        pairs = handoff_continue.jobs(paths, trials)
        for (g, r), a in zip(pairs, map(json.loads, f), strict=True):
            if any(g[k] != a[k] for k in cost_trial.KEYS):
                raise ValueError("wrong reaction")
            if a["one"] == a["finish"]:
                continue
            key = (g["group"], g["game"], g["side"])
            keys.append(key)
            line, score = cost_trial.line(g, r)
            t, old, new = r["edits"][0]
            k = t + 2
            if (
                a["one"] != score
                or a["ply"] != k + 1
                or line[k][1:3] != a["old"]
                or line[k][0]
            ):
                raise ValueError("wrong second fork")
            own, first = private_setup(g["board"], 0), g["first"]
            root = reconstruct(own, 0, first, line[:t])
            q = handoff.offer(root, tuple(old))
            if not q or q.move != tuple(new):
                raise ValueError("wrong opening")
            # No real opponent setup or continuation goes to the worker.
            pending = handoff_follow.Pending(root, q)
            for i in range(COUNT):
                yield (
                    key,
                    i,
                    own,
                    first,
                    line[:k],
                    pending,
                    tuple(a["old"]),
                    tuple(a["new"]),
                )
    if tuple(keys) != CASES:
        raise ValueError("different pilot cases")


def response(line):
    hit = line[0][3] == 1
    lost = hit and len(line) > 1 and line[1][2] == line[0][2] and line[1][3] in (1, 3)
    return int(hit), int(lost)


@torch.no_grad()
def run(job):
    key, i, own, f, h, pending, old, new = job
    base = games.ev.web.player
    v = reconstruct(own, 0, f, h)
    b = paired_reserve.sample(base.actor, base.base.nets, v, count=COUNT, seed=SEED)[i]
    inputs = list(unchanged(v, b, f, h))
    match.verify_choice(base, inputs, None, (old, advance140.State()))
    match.verify_choice(
        handoff_follow.Finish(base), inputs, pending, (new, handoff.State(decided=True))
    )
    _, y = cost_stress.play(base, b, f, h, old)
    line, z = cost_stress.play(base, b, f, h, new)
    hit, lost = response(line)
    return {"key": key, "i": i, "one": y, "finish": z, "hit": hit, "lost": lost}


def report(path):
    counts = {k: Counter() for k in CASES}
    with path.open() as f:
        keys = [(k, i) for k in CASES for i in range(COUNT)]
        for (k, i), r in zip(keys, map(json.loads, f), strict=True):
            if tuple(r["key"]) != k or r["i"] != i:
                raise ValueError("wrong pilot draw")
            one, finish = r["one"], r["finish"]
            counts[k].update(
                one=one,
                finish=finish,
                gain=int(finish > one),
                loss=int(finish < one),
                hit=r["hit"],
                lost=r["lost"],
            )
    for k, row in counts.items():
        print(k, dict(row))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("reactions", type=Path)
    p.add_argument("paths", type=Path, nargs=2)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs(a.paths, a.trials, a.reactions))
    report(a.output)
