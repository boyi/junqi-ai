"""Sample the entries actually preferred by search and replay both decisions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import bucket, replay
from junqi.models.policy import load_actor
from junqi.search.commitment import proposal
from junqi.training.storage import records
from scripts.commitment_data import event
from scripts.engineer_pairs import finish
from scripts.pursuit_examples import positions
from scripts.search_labels import replay_line
from scripts.teach_probe import best


def setup(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)
    if (
        actor.search.engagement is None
        or actor.search.commitment is not None
        or actor.search.recheck_entry
    ):
        raise ValueError("expected 061")


def sample(job):
    idx, r, valid = job
    b = r["initial"]
    allowed = [8] if valid else range(8)
    if not all(
        bucket(side) in allowed for side in (b[30:], [-t for t in b[:30][::-1]])
    ):
        raise ValueError("wrong split")
    replay(r)
    for t, p, v, raids in positions(r):
        attack = best(v, probabilities(actor, v))
        if attack not in raids:
            continue
        plan = proposal(actor, v, attack)
        if not plan or plan["x"][0] >= 0.80:
            continue
        board = b if not p else [-u for u in b[::-1]]
        lines = []
        for m in plan["moves"]:
            line = finish(board, v, m, actor, actor)
            replay_line(board, v, m, line)
            lines.append(line)
        return {
            "idx": idx,
            "t": t,
            "p": p,
            "ms": plan["moves"],
            "x": plan["x"],
            "lines": lines,
            "outcome": event(lines[0]["events"]),
            "scores": [line["score"] for line in lines],
        }
    return None


def jobs(folders, valid):
    seen = set()
    for folder in folders:
        for row in records(folder / ("valid.jsonl" if valid else "train.jsonl")):
            board = row["initial"]
            key = min(tuple(board), tuple(-v for v in board[::-1]))
            if key in seen:
                raise ValueError("duplicate opening")
            seen.add(key)
            yield len(seen) - 1, row, valid


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--valid", action="store_true")
    a = p.parse_args()
    with (
        a.out.open("x") as f,
        ProcessPoolExecutor(a.workers, initializer=setup, initargs=(a.base,)) as pool,
    ):
        for row in pool.map(sample, jobs(a.folders, a.valid)):
            if row is not None:
                print(json.dumps(row), file=f, flush=True)
