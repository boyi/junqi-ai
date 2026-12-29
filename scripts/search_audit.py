"""Reproduce a first divergence under masked inference and a legal mine swap."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.contest import assess
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.contest_replay import play_out
from scripts.formation_twins import swap_mine
from scripts.safe_replay import invariant
from scripts.search_arena import DUELS
from scripts.teach_probe import best


def initialize(control, fast, search):
    global models
    torch.set_num_threads(1)
    models = {
        k: load_actor(path)
        for k, path in zip(
            ("control", "fast", "search"), (control, fast, search), strict=True
        )
    }


def confirm(v, actors, duel, moves):
    """Both critics can only replace the same officer with the same engineer."""
    rng = Random(95568 + len(v.history))
    dist = {key: invariant(m, v, rng) for key, m in actors.items()}
    selected = {key: best(v, z) for key, z in dist.items()}
    new, old = DUELS[duel]
    if (selected[old], selected[new]) != tuple(map(tuple, moves)):
        raise ValueError("paired decisions do not reproduce")
    before = selected["control"]
    estimates = {}
    for key in ("fast", "search"):
        info = assess(actors[key].search, v, before)
        if info is None or selected[key] != (info.move if info.gain > 0 else before):
            raise ValueError("disagreement unrelated to the paired value heads")
        estimates[key] = info
    pair = before, estimates["search"].move
    if set(pair) != {selected[old], selected[new]} or estimates["fast"].move != pair[1]:
        raise ValueError("different proposals")
    return pair, dist, estimates


def branch(row, event, actors, duel):
    v = decision(row, event["t"])
    (before, other), dist, est = confirm(v, actors, duel, event["ms"])
    # The referee cannot contribute to candidate generation.
    b = row["initial"]
    if event["p"]:
        b = [-x for x in reversed(b)]
    swapped = swap_mine(b, v, before[1])
    lines = []
    for board in (b, swapped):
        if board is None:
            continue
        masked = Simulation(board, v.history).decision()
        if masked != v or any(
            probabilities(m, masked) != dist[key] for key, m in actors.items()
        ):
            raise ValueError(
                "different move probabilities under an equivalent hidden army"
            )
        if duel != "direct":
            lines.append(
                {
                    "b": board,
                    "plays": [
                        play_out(board, v, m, actors["control"])
                        for m in (before, other)
                    ],
                }
            )
    return dict(
        **event,
        rank=v.board[before[0]],
        officer=before,
        engineer=other,
        mine=b[before[1]] == -11,
        belief=est["search"].p,
        search=est["search"].gain,
        fast=est["fast"].gain,
        twin=swapped is not None,
        lines=lines,
    )


def audit(path):
    duel = path.parents[1].name
    rows = list(records(path))
    return {
        "duel": duel,
        "family": path.parent.name,
        "file": path.name,
        "forks": [branch(rows[x["game"] - 1], x, models, duel) for x in changes(rows)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("control", "fast", "search", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    paths = sorted(args.out.glob("*/*/*.jsonl"))
    if not paths or {f.parents[1].name for f in paths} != set(DUELS):
        p.error("expected all three paired comparisons")
    with ProcessPoolExecutor(
        args.workers,
        initializer=initialize,
        initargs=(args.control, args.fast, args.search),
    ) as pool:
        for result in pool.map(audit, paths):
            print(json.dumps(result), flush=True)
