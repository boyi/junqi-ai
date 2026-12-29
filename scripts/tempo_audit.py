"""Score policies on their own histories, using 061 as a masked action oracle."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch

from junqi.envs.game import rotate
from junqi.models.entry_replies import advance
from junqi.training.storage import records
from scripts import tempo_pairs
from scripts.check_draws import choose
from scripts.fit_entry_replies import examples
from scripts.tempo_traces import initial


def run_policy(model, row, ask):
    pairs = list(initial(row))
    sims = [s for s, _ in pairs]
    trials = [[] for _ in pairs]
    for ply in (2, 3, 4):
        expected = []
        for s, line in pairs:
            if s.game.is_terminal():
                expected.append(None)
                continue
            v = s.decision()
            shifted = s.prefix != line[: ply - 1]
            if shifted:
                move = ask(v)
            else:
                e = line[ply - 1]
                move = rotate(e[1:3], e[0])
            expected.append((v, move, shifted))
        advance(model, model.search.entry_replies, sims)
        for sim, item, trace in zip(sims, expected, trials, strict=True):
            if item is None:
                continue
            v, target, changed = item
            e = sim.prefix[-1]
            move = rotate(e[1:3], e[0])
            trace.append(
                {
                    "target": target,
                    "move": move,
                    "shifted": changed,
                    "quiet": v.board[target[1]] == 0,
                }
            )
    return trials


@torch.no_grad()
def evaluate(row):
    actors = tempo_pairs.players
    base = actors["base"]
    list(examples(base, row, True))

    @lru_cache(maxsize=256)
    def ask(v):
        return choose(base, v)

    return {
        "key": row["key"],
        "policies": {
            name: run_policy(actors[name], row, ask)
            for name in ("prior", "spatial", "main")
        },
    }


def summary(path):
    stats = Counter()
    for row in records(path):
        for name, trial in row["policies"].items():
            for index, line in enumerate(trial):
                if not line:
                    continue
                stats[name, "line", "count"] += 1
                stats[name, "line", "match"] += int(
                    all(a["move"] == a["target"] for a in line)
                )
                for ply, a in enumerate(line, 2):
                    groups = ["all", str(ply)]
                    if a["quiet"]:
                        groups.append("quiet")
                    if a["shifted"]:
                        groups.append("changed")
                    if index % 2 and ply == 2:
                        groups.append("wait")
                        if a["quiet"]:
                            groups.append("quiet_wait")
                    for g in groups:
                        stats[name, g, "count"] += 1
                        stats[name, g, "source"] += int(a["target"][0] == a["move"][0])
                        stats[name, g, "destination"] += int(
                            a["target"][1] == a["move"][1]
                        )
                        stats[name, g, "match"] += int(a["move"] == a["target"])
    for name in ("prior", "spatial", "main"):
        for key in (
            "all",
            "quiet",
            "wait",
            "quiet_wait",
            "2",
            "3",
            "4",
            "changed",
            "line",
        ):
            print(
                name,
                key,
                *(
                    stats[name, key, k]
                    for k in ("count", "source", "destination", "match")
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "prior", "leaf", "spatial", "main", "cases", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    weights = (args.base, args.prior, args.leaf, args.spatial, args.main, None)
    with (
        args.out.open("x") as f,
        ProcessPoolExecutor(
            args.workers, initializer=tempo_pairs.setup, initargs=weights
        ) as pool,
    ):
        for result in pool.map(evaluate, records(args.cases)):
            print(json.dumps(result, separators=(",", ":")), file=f, flush=True)
    summary(args.out)
