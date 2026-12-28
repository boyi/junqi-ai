"""Generate paired terminal returns after one move under two hidden assignments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import bucket, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.probe import eligible, features, propose
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import append, records


def init(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)


def training(board):
    return max(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) < 8


def twins(board, v, j, rng, *, belongs=training):
    """Pair one army with a second by exchanging exactly two ranks."""
    if not belongs(board) or not 1 <= -board[j] <= 11:
        raise ValueError("expected an eligible attack on an enemy piece")
    mine = board[j] == -11
    cells = [
        k
        for k in (0, 2, 4, 5, 6, 7, 8, 9)
        if (1 <= -board[k] <= 10 if mine else board[k] == -11)
    ]
    rng.shuffle(cells)
    for k in cells:
        other = board.copy()
        other[j], other[k] = other[k], other[j]
        if not belongs(other):
            continue
        try:
            sim = Simulation(other, v.history)
        except ValueError:
            continue
        if not sim.game.is_terminal() and sim.decision() == v:
            return (other, board) if mine else (board, other)
    return None


def candidate(rec, rng):
    if not training(rec["initial"]):
        raise ValueError("expected training games")
    replay(rec)
    # Screen archived attacks before inspecting any hidden target.
    for t, (side, x, y, *_) in enumerate(rec["events"]):
        move = rotate((x, y), side)
        j = move[1]
        if j >= 10 or j in (1, 3):
            continue
        v = decision(rec, t)
        if not eligible(v, move):
            continue
        ev = Evidence(v.history)
        guard = Guard(v, ev)
        prior = neural_prior(actor, v)
        alt = propose(v, move, guard, prior)
        if alt is None:
            continue
        pred = actor.search.distribution(ev, v.history).tolist()
        row = {
            "game": rec["game"],
            "ply": t + 1,
            "move": move,
            "alt": alt,
            "x": features(v, move, alt, pred, prior),
        }
        board = rec["initial"]
        if side:
            board = [-x for x in board[::-1]]
        worlds = twins(board, v, j, rng)
        if worlds:
            # Hash both initial boards only for disjointness checks.
            row["boards"] = [
                sha256(bytes(x + 12 for x in b)).hexdigest() for b in worlds
            ]
            sims = []
            for world in worlds:
                for m in (move, alt):
                    sim = Simulation(world, v.history)
                    if sim.decision() != v:
                        raise ValueError("inconsistent prefix")
                    sim.move(m)
                    sims.append(sim)
            return row, sims
    return None


def batch(job):
    seed, games = job
    sims, rows = [], []
    for i, rec in enumerate(games):
        result = candidate(rec, Random(seed + i))
        if result:
            row, branches = result
            rows.append(row)
            sims.extend(branches)
    # Frozen informed actor plays both seats from separate observation histories.
    scores = finish(actor, sims)
    for i, row in enumerate(rows):
        row["score"] = scores[i * 4 : i * 4 + 4]
    return rows


def run(model, games, out, workers, seed, limit):
    if out.exists():
        raise ValueError("output already exists")
    if limit <= 0:
        raise ValueError("expected positive game count")
    data = list(records(games))[:limit]
    if not data:
        raise ValueError("no training games")
    jobs = [(seed + i, data[i : i + 32]) for i in range(0, len(data), 32)]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        n = 0
        for i, rows in enumerate(pool.map(batch, jobs), 1):
            append(out, rows)
            n += len(rows)
            if i % 16 == 0 or i == len(jobs):
                print(i, len(jobs), n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "games", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=49141)
    p.add_argument("--limit", type=int, default=8192)
    run(**vars(p.parse_args()))
