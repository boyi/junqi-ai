"""Freeze masked positions on one host; compare decisions on several hosts."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.sampling import opening
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose


def freeze(paths, seed):
    """One game per quarter per opening. No filtering by action, rank or result."""
    rng = Random(seed)
    for path in paths:
        count = 0
        for r in records(path):
            if count % 4 == 0:
                order = rng.sample(range(4), 4)
                board = r["initial"]
            elif board != r["initial"]:
                raise ValueError("expected four games on one layout")
            q = order[count % 4]
            length = len(r["events"])
            t = rng.randrange(q * length // 4, (q + 1) * length // 4)
            v = decision(r, t)
            events = [[*e[:4], *e[5:]] for e in v.history]
            row = {
                "own": opening(v)[30:],
                "first": events[0][0] if events else 0,
                "events": events,
            }
            if observe(row) != v:
                raise ValueError("masked prefix changed the observation")
            yield row
            count += 1
        if not count or count % 4:
            raise ValueError("incomplete swap group")


def observe(row):
    if set(row) != {"own", "first", "events"} or len(row["own"]) != 30:
        raise ValueError("expected a private half-board and public events")
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest="action")
    export = commands.add_parser("freeze")
    export.add_argument("paths", nargs="+", type=Path)
    export.add_argument("--seed", type=int, default=60576)
    play = commands.add_parser("play")
    play.add_argument("positions", type=Path)
    play.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "freeze":
        print(json.dumps(list(freeze(args.paths, args.seed)), separators=(",", ":")))
    else:
        torch.set_num_threads(1)
        actors = [load_actor(p) for p in args.models]
        for row in json.loads(args.positions.read_text()):
            view = observe(row)
            print(json.dumps([choose(a, view) for a in actors]), flush=True)
