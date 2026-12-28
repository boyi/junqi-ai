"""Sample early play with search enabled, holding out entire layouts by bucket."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch
from junqi._engine import Game

from junqi.envs.game import BOARD, RULES, Memory, private_setup, rotate
from junqi.models.contact import LIMIT
from junqi.models.policy import load_actor
from junqi.training.storage import append
from scripts.check_draws import choose
from scripts.posterior_games import half


def init(a, b):
    global actors
    torch.set_num_threads(1)
    actors = (load_actor(a), load_actor(b))


def play(job):
    index, board, first = job
    game = Game(board, first)
    players = [Memory(private_setup(board, p), p, first) for p in (0, 1)]
    events = []
    for _ in range(LIMIT):
        if game.is_terminal():
            break
        side = game.current_player()
        v = players[side].decision()
        move = choose(actors[side ^ (index % 2)], v)
        event = game.step(rotate(move, side))
        events.append(event)
        for m in players:
            m.push(event)
    return {
        "game": index,
        "rules": RULES,
        "board": BOARD,
        "initial": board,
        "first": first,
        "events": events,
    }


def jobs(rng, size, valid, seen):
    for index in range(size):
        a, b = half(rng, valid), half(rng, valid)
        board = [-r for r in b[::-1]] + a
        key = min(tuple(board), tuple(-x for x in board[::-1]))
        if key in seen:
            raise ValueError("duplicate opening")
        seen.add(key)
        yield index, board, (index // 2) % 2


def run(a, b, out, seed, train, valid, workers):
    if min(train, valid) < 1:
        raise ValueError("empty split")
    out.mkdir(parents=True, exist_ok=False)
    rng, seen = Random(seed), set()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(a, b)) as pool:
        for name, size in (("train", train), ("valid", valid)):
            for k, r in enumerate(
                pool.map(play, jobs(rng, size, name == "valid", seen)), 1
            ):
                append(out / f"{name}.jsonl", [r])
                if k % 32 == 0 or k == size:
                    print(name, k, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("a", "b", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=581010)
    p.add_argument("--train", type=int, default=512)
    p.add_argument("--valid", type=int, default=128)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
