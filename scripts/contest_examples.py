"""Generate paired terminal targets. Only the referee sees the actual opponent."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from junqi.training.storage import append, records
from scripts.posterior_examples import chunks


def contests(v):
    """One engineer per officer and ambiguous rear target, before the played action."""
    engineers = {}
    for i, j in sorted(v.actions):
        if (
            j < 10
            and j not in (1, 3)
            and v.board[i] == 1
            and v.board[j] == -13
            and not v.moved[j]
        ):
            engineers.setdefault(j, (i, j))
    if engineers:
        for i, j in v.actions:
            if j in engineers and 4 <= v.board[i] <= 9:
                yield (i, j), engineers[j]


def openings(memory, events):
    seen = set()
    for ply, event in enumerate(events):
        if memory.turn == memory.side:
            v = memory.decision()
            for officer, engineer in contests(v):
                key = (officer[1], v.board[officer[0]])
                if key not in seen:
                    seen.add(key)
                    yield ply, v, officer, engineer
        memory.push(event)


def pairs(game):
    if game["players"] != ["fast", "fast"]:
        raise ValueError("expected fast self-play")
    replay(game)
    board = game["initial"]
    for side in (0, 1):
        memory = Memory(private_setup(board, side), side, game["first"])
        for ply, v, officer, engineer in openings(memory, game["events"]):
            initial = board if not side else [-x for x in reversed(board)]
            sims = []
            for move in (officer, engineer):
                s = Simulation(initial, v.history)
                if s.decision() != v:
                    raise ValueError("inconsistent observation")
                s.move(move)
                sims.append(s)
            yield (
                {
                    "game": game["game"],
                    "side": side,
                    "ply": ply,
                    "moves": [officer, engineer],
                    "rank": v.board[officer[0]],
                    "mine": initial[officer[1]] == -11,
                },
                sims,
            )


def init(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)


def batch(games):
    rows, sims = [], []
    for game in games:
        for row, pair in pairs(game):
            rows.append(row)
            sims.extend(pair)
    scores = finish(actor, sims)
    return [dict(row, scores=scores[2 * i : 2 * i + 2]) for i, row in enumerate(rows)]


def collect(model, data, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        for name, allowed in (("valid", [8]), ("train", range(8))):
            games = records(data / f"{name}.jsonl")
            total = 0
            for i, rows in enumerate(pool.map(batch, chunks(games, allowed)), 1):
                append(out / f"{name}.jsonl", rows)
                total += len(rows)
                if i % 16 == 0:
                    print(name, i, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=6)
    collect(**vars(p.parse_args()))
