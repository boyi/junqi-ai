"""Fork first follow-through changes from 036 vs 035, keeping the opponent fixed."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import replay
from junqi.models.policy import load_actor
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.rescue_replay import finish, first_change


def init(paths):
    global actors
    torch.set_num_threads(1)
    actors = tuple(load_actor(path) for path in paths)


def trials(path):
    broad, strict, base = actors
    data = list(records(path))
    rng = Random(45361)
    out = []
    for i, r in enumerate(data):
        replay(r)
        if i % 4 >= 2:
            continue
        event = first_change(r, data[i + 2], broad, base, rng)
        if not event or event["reason"] != "follow":
            continue
        # Reuse the seat that originally chose to continue the plan. The
        # counterpart in the swapped game has a different opponent later.
        record = next(x for x in (r, data[i + 2]) if x["game"] == event["game"])
        v = decision(record, event["ply"] - 1)
        move = choose(strict, v)
        board = record["initial"]
        side = record["players"].index("new")
        if side:
            board = [-x for x in board[::-1]]
        result = finish(board, v, move, strict, base, event["depth"])
        winner = record["result"][0]
        score = 0.5 if winner == 2 else int(winner == side)
        out.append(
            dict(
                folder=path.parent.name,
                file=path.name,
                game=record["game"],
                ply=event["ply"],
                broad=score,
                strict=result["score"],
                same=move == event["move"],
            )
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("broad", "strict", "base"):
        parser.add_argument(name, type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    paths = (args.broad, args.strict, args.base)
    files = [p for folder in args.folders for p in sorted(folder.glob("*.jsonl"))]
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(paths,)) as pool:
        for rows in pool.map(trials, files):
            for row in rows:
                print(json.dumps(row), flush=True)
