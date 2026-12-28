"""Select posterior examples by public reachability, then attach referee labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import torch

from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.joint import LAYOUTS
from junqi.search.posterior import domains, inputs, intact, layouts
from junqi.training.storage import append, records


def opportunities(mem, events, search):
    seen = set()
    for ply, event in enumerate(events, 1):
        if mem.turn == mem.side:
            v = mem.decision()
            targets = {
                j
                for _, j in v.actions
                if j < 10 and j not in (1, 3) and v.board[j] == -13 and not v.moved[j]
            }
            if targets:
                ev = Evidence(v.history)
                opts = domains(ev)
                broken = not intact(opts)
                if broken not in seen:
                    ids = layouts(opts)
                    uncertain = [
                        j
                        for j in sorted(targets)
                        if 0 < sum(j in LAYOUTS[k][1:] for k in ids) < len(ids)
                    ]
                    if uncertain:
                        pred = search.distribution(ev, v.history).tolist()
                        yield {
                            "ply": ply,
                            "broken": broken,
                            "targets": uncertain,
                            "support": ids,
                            "old": [row[10] for row in pred[:10]],
                            "x": inputs(v, ev, pred),
                        }
                        seen.add(broken)
                        if broken:
                            return
        mem.push(event)


def examples(game, search):
    replay(game)
    board = game["initial"]
    for side in (0, 1):
        mem = Memory(private_setup(board, side), side, game["first"])
        for row in opportunities(mem, game["events"], search):
            truth = board[-10:][::-1] if side else [-p for p in board[:10]]
            label = LAYOUTS.index(
                (truth.index(12), *(i for i, p in enumerate(truth) if p == 11))
            )
            if label not in row["support"]:
                raise ValueError("incompatible referee label")
            yield dict(game=game["game"], side=side, label=label, **row)


def init(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)


def batch(rows):
    return [ex for game in rows for ex in examples(game, actor.search)]


def chunks(games, allowed):
    while rows := list(islice(games, 64)):
        for row in rows:
            board = row["initial"]
            if any(
                bucket(half) not in allowed
                for half in (board[30:], [-p for p in board[:30][::-1]])
            ):
                raise ValueError("formation in wrong split")
        yield rows


def collect(model, data, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        for name, allowed in (("train", range(8)), ("valid", [8])):
            games = records(data / f"{name}.jsonl")

            total = 0
            for i, rows in enumerate(pool.map(batch, chunks(games, allowed)), 1):
                append(out / f"{name}.jsonl", rows)
                total += len(rows)
                if i % 16 == 0:
                    print(name, i, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    collect(**vars(p.parse_args()))
