"""Matched terminal returns for the first high-officer gate attack on each side."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.formation_pool import ARMS, WEB, draw
from junqi.models.assault import attack, candidates, inputs
from junqi.models.choice_belief import load
from junqi.models.policy import encode
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import formation_arena as arena
from scripts.crossed_pairs import identity

FAMILIES = ("web", "mix", "advanced", "random")
BASE = Path("junqi/web/tactic061.pt")
BELIEF = Path("experiments/choice119.pt")


def blocks(split, count, seed):
    """Equal counts of the 16 family pairs, after opening edits and partition."""
    if count < 1 or count % 32:
        raise ValueError("need whole blocks of 32 pairs")
    rng = arena.stream(seed, ("attack", split))
    seen = set()

    def half(family):
        arm = {"web": WEB, "mix": ARMS}.get(family, [family])
        h = draw(rng.choice(arm), split, rng)
        key = identity(h)
        if key in seen:
            raise ValueError("duplicate or reflected half")
        seen.add(key)
        return h

    for n in range(count // 32):
        group = []
        for i in range(32):
            families = FAMILIES[i % 4], FAMILIES[i // 4 % 4]
            own, rival = map(half, families)
            board = [-r for r in rival[::-1]] + own
            group.append((32 * n + i, families, board))
        yield group


def setup():
    global nets
    arena.setup(BASE, {})
    nets = load(BELIEF)


def first(record, side):
    """The recorded move only screens positions. No outcome enters the proposal."""
    mem = Memory(private_setup(record["initial"], side), side, record["first"])
    for t, e in enumerate(record["events"]):
        if e[0] == side and e[2] in (range(50, 60) if side else range(10)):
            v = mem.decision()
            move = rotate(e[1:3], side)
            if attack(v, move):
                yield t, v, move
        mem.push(e)


@torch.no_grad()
def batch(group):
    actor = arena.players["plain"]
    records = arena.play_batch([r[2] for r in group], "plain")
    data = [
        {"n": n, "families": family, "board": b, "cases": []} for n, family, b in group
    ]
    sims, labels = [], []
    for index, record in enumerate(records):
        row = data[index // 2]
        for side in (0, 1):
            for t, v, move in first(record, side):
                p = actor(encode([v], informed=True))[0].softmax(0).tolist()
                if v.actions[p.index(max(p))] != move:
                    raise ValueError("control drift")
                pair = candidates(v, p)
                if pair is None:
                    continue
                a, b = pair
                features = inputs(v, p, pair, nets)
                # Only now consult the referee, using the same army and prefix.
                board = row["board"]
                if side:
                    board = [-r for r in board[::-1]]
                s = Simulation(board, v.history)
                if s.decision() != v:
                    raise ValueError("wrong private observation")
                s.move(v.actions[b])
                score = arena.points(record)
                case = {
                    "side": side,
                    "first": record["first"],
                    "t": t,
                    "moves": (v.actions[a], v.actions[b]),
                    "x": features,
                    "result": record["events"][t][3],
                    "attack": 1 - score if side else score,
                }
                row["cases"].append(case)
                sims.append(s)
                labels.append(case)
                break
    for case, score in zip(labels, finish(actor, sims), strict=True):
        case["other"] = score
    return data


def run(output, split, count, seed, workers):
    done = 0
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup) as pool,
    ):
        for k, rows in enumerate(pool.map(batch, blocks(split, count, seed)), 1):
            for r in rows:
                done += len(r["cases"])
                print(json.dumps(r, separators=(",", ":")), file=out)
            if k % 8 == 0 or k == 1:
                out.flush()
                print(k * 32, done, flush=True)
    print(count, done, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("train", "dev", "test"))
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
