"""Audit a frozen pair's history. Only fork a move chosen from the public prefix."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.posterior import eligible, update
from junqi.training.storage import records
from scripts.rescue_replay import finish
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def forks(record, actor, base, other, rng):
    replay(record)
    side = record["players"].index("new")
    mem = Memory(private_setup(record["initial"], side), side, record["first"])
    for t, event in enumerate(record["events"]):
        if (
            event[0] == side
            and 7 <= mem.board[event[1]] <= 9
            and mem.board[event[2]] == -13
        ):
            v = mem.decision()
            old = rotate(event[1:3], side)
            if old[1] < 10 and old[1] not in (1, 3) and not v.moved[old[1]]:
                yield from inspect(record, t, v, old, actor, base, other, rng)
        mem.push(event)


def inspect(rec, t, v, old, actor, base, other, rng):
    ev = Evidence(v.history)
    if not eligible(v, Guard(v, ev), old):
        return
    pred = base.search.distribution(ev, v.history).tolist()
    revised = update(v, ev, pred, actor.search.posterior)
    if revised is pred:
        return
    if best(v, invariant(base, v, rng)) != old:
        raise ValueError("base move mismatch")
    new = best(v, invariant(actor, v, rng))
    # Referee evaluation begins only after fixing both public moves.
    board = rec["initial"]
    side = rec["events"][t][0]
    if side:
        board = [-x for x in board[::-1]]
    winner = rec["result"][0]
    before = after = 0.5 if winner == 2 else float(winner == side)
    if new != old:
        if finish(board, v, old, base, other, 1)["score"] != before:
            raise ValueError("baseline continuation mismatch")
        after = finish(board, v, new, base, other, 1)["score"]
    i, j = old
    a, b = new
    yield {
        "game": rec["game"],
        "ply": t + 1,
        "old": old,
        "new": new,
        "rank": v.board[i],
        "replacement": v.board[a],
        "prior": pred[j][10],
        "posterior": revised[j][10],
        "mine": board[j] == -11,
        "hits": 7 <= v.board[a] <= 9
        and v.board[b] == -13
        and not v.moved[b]
        and board[b] == -11,
        "before": before,
        "after": after,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "base", "other"):
        p.add_argument(key, type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    models = [load_actor(path) for path in (args.model, args.base, args.other)]
    rng = Random(56501)
    for folder in args.folders:
        for path in sorted(folder.glob("*.jsonl")):
            for rec in records(path):
                for row in forks(rec, *models, rng):
                    print(
                        json.dumps(dict(folder=folder.name, file=path.name, **row)),
                        flush=True,
                    )
