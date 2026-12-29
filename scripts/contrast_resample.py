"""Cross both rank distributions with both seeds on masked entry decisions."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.contrast import worlds
from junqi.models.policy import load_actor
from junqi.search.commitment import proposal
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.engineer_pairs import finish
from scripts.sampling_replay import observe
from scripts.search_labels import replay_line

TAGS = ("paired062learned", "paired062flat")


def cells(actor, case, count=16):
    """Never pass the caller's hidden army through to sampling or play."""
    v = observe(case["view"])
    attack = choose(actor, v)
    plan = proposal(actor, v, attack)
    if not plan or list(map(list, plan["moves"])) != case["moves"]:
        raise ValueError("entry pair differs from the frozen decision")
    for seed, tag in enumerate(TAGS):
        offsets = [0, 0]
        for source, board in worlds(actor.search, v, tag=tag, count=count):
            key = (case["case"], seed, source, offsets[source])
            offsets[source] += 1
            yield key, board, v, plan["moves"]


def setup(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)


def play(item):
    key, board, v, moves = item
    lines = [finish(board, v, m, actor, actor) for m in moves]
    for m, line in zip(moves, lines, strict=True):
        replay_line(board, v, m, line)
    return {"key": key, "board": board, "lines": lines}


def summarize(rows, count=16):
    """Report changes of sign, keeping ties and correlated draws separate."""
    groups = {}
    for row in rows:
        case, seed, source, index = row["key"]
        if seed not in (0, 1) or source not in (0, 1) or index not in range(count):
            raise ValueError("invalid cell")
        cell = groups.setdefault(case, {}).setdefault((seed, source), {})
        if index in cell:
            raise ValueError("duplicate draw")
        a, b = [entry["score"] for entry in row["lines"]]
        if a not in (0, 0.5, 1) or b not in (0, 0.5, 1):
            raise ValueError("invalid score")
        cell[index] = b - a
    if not groups or count < 1:
        raise ValueError("empty comparison")
    counts = Counter()
    for case, grid in groups.items():
        if len(grid) != 4 or any(len(cell) != count for cell in grid.values()):
            raise ValueError("incomplete crossover")
        delta = {k: sum(v.values()) / count for k, v in grid.items()}
        for i in range(2):
            for key, a, b in [
                (f"source_at_seed_{i}", delta[i, 0], delta[i, 1]),
                (f"seed_at_source_{i}", delta[0, i], delta[1, i]),
            ]:
                counts[key + "_flips"] += int(a * b < 0)
                counts[key + "_ties"] += int(a * b == 0)
        u, v = [(delta[0, j] + delta[1, j]) / 2 for j in range(2)]
        counts["pooled_flips"] += int(u * v < 0)
        counts["pooled_ties"] += int(u * v == 0)
        counts["both_seeds_flip"] += int(
            all(delta[i, 0] * delta[i, 1] < 0 for i in range(2))
        )
        counts["stable_opposition"] += int(
            delta[0, 0] * delta[1, 0] > 0
            and delta[0, 1] * delta[1, 1] > 0
            and u * v < 0
        )
        counts["cases"] += 1
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "cases", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    setup(args.base)
    todo = (job for case in records(args.cases) for job in cells(actor, case))
    with (
        args.out.open("x") as stream,
        ProcessPoolExecutor(
            args.workers, initializer=setup, initargs=(args.base,)
        ) as pool,
    ):
        for r in pool.map(play, todo):
            print(json.dumps(r), file=stream, flush=True)
    print(json.dumps(summarize(records(args.out)), sort_keys=True))
