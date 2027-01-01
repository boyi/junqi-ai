"""Post-hoc checks of three score reversals. Do not use for policy selection."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, last_bomb, paired_reserve
from scripts import cost_stress, last_report
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged

CASES = {(163, 1): "contact", (211, 0): "contact", (219, 1): "retreat"}
COUNT = 12
SEED = 16681


def jobs(source, results):
    found = set()
    with results.open() as src:
        for (g, _), rows in zip(
            match.source([source]), map(json.loads, src), strict=True
        ):
            key = g["game"], g["side"]
            if g["group"] != "166":
                raise ValueError("wrong cohort")
            if key not in CASES:
                continue
            mode = CASES[key]
            row = rows[mode]
            _, y, _ = last_report.result(g, row, mode)
            if y == g["score"] or len(row["edits"]) != 1:
                raise ValueError("expected a single edit with different score")
            found.add(key)
            t, old, new = row["edits"][0]
            # Neither the original opponent nor the original scores go to the worker.
            for i in range(COUNT):
                yield (
                    key,
                    i,
                    private_setup(g["board"], 0),
                    g["first"],
                    g["events"][:t],
                    tuple(old),
                    tuple(new),
                )
    if found != set(CASES):
        raise ValueError("missing case")


@torch.no_grad()
def run(job):
    key, i, own, f, h, old, new = job
    v = reconstruct(own, 0, f, h)
    base = games.ev.web.player
    agent = last_bomb.Player(base, CASES[key])
    board = paired_reserve.sample(
        base.actor, base.base.nets, v, count=COUNT, seed=SEED
    )[i]
    scores = []
    for policy, move in ((base, old), (agent, new)):
        match.verify_choice(
            policy, unchanged(v, board, f, h), None, (move, advance140.State())
        )
        _, y = cost_stress.play(base, board, f, h, move)
        scores.append(y)
    return {"key": key, "i": i, "scores": scores}


def report(path):
    counts = {key: Counter() for key in CASES}
    with path.open() as f:
        keys = [(key, i) for key in sorted(CASES) for i in range(COUNT)]
        for (key, i), r in zip(keys, map(json.loads, f), strict=True):
            if tuple(r["key"]) != key or r["i"] != i:
                raise ValueError("wrong fork")
            old, new = r["scores"]
            counts[key].update(
                base=old, new=new, gain=int(new > old), loss=int(new < old)
            )
    for key, scores in counts.items():
        print(key, dict(scores))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    games.write(args.output, args.workers, run, jobs(args.source, args.results))
    report(args.output)
