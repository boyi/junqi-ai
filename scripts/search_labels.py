"""Replay two matched attacks to terminal with fast and full-search policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import torch

from junqi.envs.game import bucket, rotate
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import append, records
from scripts import search_targets
from scripts.contest_replay import play_out


def context(row, split):
    b = row["initial"]
    t = row["ply"]
    side = row["first"] ^ (t % 2)
    if (
        len(row["events"]) != t
        or side != row["side"]
        or split not in ("valid", "train")
        or any(
            bucket(h) not in (range(8) if split == "train" else (8,))
            for h in (b[30:], [-x for x in b[:30][::-1]])
        )
    ):
        raise ValueError("bad prefix or formation in wrong split")
    v = decision(row, t)
    board = [-x for x in reversed(b)] if side else b
    if Simulation(board, v.history).decision() != v:
        raise ValueError("inconsistent replay")
    return v, board


def replay_line(board, v, move, line):
    sim = Simulation(board, v.history)
    if not line["events"] or tuple(line["events"][0][1:3]) != tuple(move):
        raise ValueError("incorrect first move")
    for e in line["events"]:
        sim.move(rotate(e[1:3], e[0]))
        if sim.prefix[-1] != tuple(e):
            raise ValueError("incorrect continuation")
    if (
        not sim.game.is_terminal()
        or line["score"] != (1 + sim.game.get_rewards()[0]) / 2
    ):
        raise ValueError("incorrect score")


def verify_proposal(row, split, model):
    v, board = context(row, split)
    moves = list(map(tuple, row["moves"]))
    proposal = search_targets.proposal(model, v)
    if (
        proposal is None
        or proposal["moves"] != moves
        or proposal["rank"] != row["rank"]
    ):
        raise ValueError("masked selection failed to reproduce")
    for key in ("x", "p"):
        torch.testing.assert_close(
            torch.tensor(row[key]), torch.tensor(proposal[key]), rtol=1e-5, atol=1e-6
        )
    sims = []
    for m in moves:
        s = Simulation(board, v.history)
        s.move(m)
        sims.append(s)
    return v, board, moves, sims


@torch.no_grad()
def label(row, split):
    model = search_targets.actor
    v, board, moves, sims = verify_proposal(row, split, model)
    fast = finish(model, sims)
    lines = [play_out(board, v, m, model) for m in moves]
    return dict(
        row,
        mine=board[moves[0][1]] == -11,
        fast=fast,
        scores=[x["score"] for x in lines],
        lines=lines,
    )


def generate(model, src, out, split, start, count, workers):
    if start < 0 or count <= 0 or workers < 1:
        raise ValueError("expected nonempty range and workers")
    data = list(islice(records(src), start, start + count))
    if len(data) != count or len({r["game"] for r in data}) != count:
        raise ValueError("missing or duplicate games")
    out.touch(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=search_targets.initialize, initargs=(model,)
    ) as pool:
        for i, row in enumerate(pool.map(label, data, [split] * count), 1):
            append(out, [row])
            if i % 16 == 0 or i == count:
                print(split, start, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "src", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("split", choices=["train", "valid"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--workers", type=int, default=6)
    generate(**vars(p.parse_args()))
