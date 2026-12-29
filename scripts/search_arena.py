"""Colour and initiative swaps with shared inference on identical masked views."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from random import Random

import torch
from junqi._engine import Game

from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.contest import reconsider
from junqi.training.games import Table
from junqi.training.storage import append
from scripts.conditional_pairs import GROUPS, jobs
from scripts.safe_pairs import openings
from scripts.teach_probe import best

DUELS = {
    "search": ("search", "control"),
    "fast": ("fast", "control"),
    "direct": ("search", "fast"),
}


def identical(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            identical(v, right[k]) for k, v in left.items()
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            identical(x, y) for x, y in zip(left, right, strict=True)
        )
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    return left == right


def initialize(control, fast, search):
    global models
    torch.set_num_threads(1)
    paths = {"control": control, "fast": fast, "search": search}
    models = {k: load_actor(path) for k, path in paths.items()}
    base = models["control"].search
    if not base.keep_mobile or base.contest is not None:
        raise ValueError("expected the frozen 054H control")
    # Sharing a prefix calculation is exact only if all other parameters match.
    payload = torch.load(control, map_location="cpu", weights_only=True)
    for path in (fast, search):
        candidate = torch.load(path, map_location="cpu", weights_only=True)
        if (
            candidate.pop("positive055", False) is not True
            or "contest055" not in candidate
        ):
            raise ValueError("expected only a replacement head and zero threshold")
        del candidate["contest055"]
        if not identical(payload, candidate):
            raise ValueError("candidate modifies shared search parameters")


def play(number, board, first, players, choose):
    table = Table(number, board, first, players)
    game = Game(board, first)
    memories = [Memory(private_setup(board, p), p, first) for p in (0, 1)]
    while not game.is_terminal():
        p = game.current_player()
        v = memories[p].decision()
        move = choose(players[p], v)
        event = game.step(rotate(move, p))
        table.events.append(event)
        for mem in memories:
            mem.push(event)
    table.result = game.result()
    row = table.record()
    replay(row)
    return row


def group(item):
    offset, board = item

    @lru_cache(maxsize=1024)
    def baseline(v):
        return probabilities(models["control"], v)

    result = {}
    for name, (new, old) in DUELS.items():

        def choose(role, v, new=new, old=old):
            search = models[new if role == "new" else old].search
            scores = baseline(v)
            if search.contest is not None:
                scores = reconsider(search, v, scores)
            return best(v, scores)

        result[name] = [
            play(
                offset + 2 * side + first + 1,
                board,
                first,
                ("new", "old")[:: 1 - 2 * side],
                choose,
            )
            for side in (0, 1)
            for first in (0, 1)
        ]
    return result


def run(control, fast, search, out, seed, blocks, workers):
    schedule(
        out, seed, blocks, workers, DUELS, initialize, (control, fast, search), group
    )


def schedule(out, seed, blocks, workers, duels, setup, paths, worker):
    if not 0 < blocks <= 1000 or workers < 1:
        raise ValueError("invalid block or worker count")
    out.mkdir(parents=True, exist_ok=False)
    for duel in duels:
        for family in GROUPS:
            (out / duel / family).mkdir(parents=True)
    todo = []
    for i, folder, s, _, web, scatter in jobs(out, seed, blocks):
        boards = openings(Random(s + i), i, web, scatter, folder.name == "free")
        for k, b in enumerate(boards):
            todo.append((folder.name, f"{i:03}.jsonl", (4 * k, b)))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=paths) as pool:
        for (family, file, (offset, _)), data in zip(
            todo, pool.map(worker, [x[-1] for x in todo]), strict=True
        ):
            for name, rows in data.items():
                append(out / name / family / file, rows)
            print(family, file, offset + 4, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("control", "fast", "search", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=821601)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
