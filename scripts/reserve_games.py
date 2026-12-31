"""Matched rollouts. Branch a second time only if the long option changes play."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import encode
from junqi.models.reserve import HORIZONS, OPENING, WIDTH, inputs, pair, speculative
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import formation_arena as arena
from scripts.assault_games import BASE, blocks


def setup():
    arena.setup(BASE, {})


def first(record, side, actor):
    mem = Memory(private_setup(record["initial"], side), side, record["first"])
    for t, event in enumerate(record["events"][:OPENING]):
        if event[0] == side and mem.board[event[1]] == 10 and mem.board[event[2]] < 0:
            v = mem.decision()
            move = rotate(event[1:3], side)
            if speculative(v, move):
                prior = actor(encode([v], informed=True))[0].softmax(0).tolist()
                if v.actions[prior.index(max(prior))] != move:
                    raise ValueError("policy drift")
                candidates = pair(v, prior)
                if candidates:
                    a, b = candidates
                    x = inputs(v, prior, candidates)
                    if len(x) != WIDTH:
                        raise ValueError("wrong feature count")
                    return v, {
                        "t": t,
                        "first": record["first"],
                        "side": side,
                        "moves": [v.actions[a], v.actions[b]],
                        "x": x,
                    }
        mem.push(event)


def extend(actor, starts):
    """Continue the four-turn line. Fork a one-turn control at first divergence."""
    short = {}
    long = [s for _, s in starts]
    for _ in range(2 * (HORIZONS[-1] - 1)):
        live = [k for k, s in enumerate(long) if not s.game.is_terminal()]
        if not live:
            break
        views = [long[k].decision() for k in live]
        logits = actor(encode(views, informed=True))
        for n, (k, v, top) in enumerate(
            zip(live, views, logits.argmax(1).tolist(), strict=True)
        ):
            s = long[k]
            m = v.actions[top]
            if s.game.current_player() == 0 and speculative(v, m):
                p = logits[n, : len(v.actions)].softmax(0).tolist()
                choices = pair(v, p)
                if choices:
                    if choices[0] != top:
                        raise ValueError("policy drift")
                    if k not in short:
                        fork = Simulation(starts[k][0], v.history)
                        if fork.decision() != v:
                            raise ValueError("mismatched fork")
                        fork.move(m)
                        short[k] = fork
                    m = v.actions[choices[1]]
            s.move(m)
    results = finish(actor, long + list(short.values()))
    controls = dict(zip(short, results[len(long) :], strict=True))
    return [
        (controls.get(k, r), r, k in short) for k, r in enumerate(results[: len(long)])
    ]


@torch.no_grad()
def batch(group):
    actor = arena.players["plain"]
    rows = [{"n": n, "families": f, "board": b, "cases": []} for n, f, b in group]
    starts = []
    labels = []
    for idx, record in enumerate(arena.play_batch([r["board"] for r in rows], "plain")):
        for side in (0, 1):
            proposal = first(record, side, actor)
            if proposal is None:
                continue
            v, case = proposal
            row = rows[idx // 2]
            board = row["board"]
            if side:
                board = [-r for r in board[::-1]]
            s = Simulation(board, v.history)
            if s.decision() != v:
                raise ValueError("mismatched start")
            s.move(case["moves"][1])
            starts.append((board, s))
            score = arena.points(record)
            case["scores"] = [1 - score if side else score]
            labels.append(case)
            row["cases"].append(case)
    for case, (one, four, changed) in zip(labels, extend(actor, starts), strict=True):
        case["scores"].extend((one, four))
        case["diverged"] = changed
    return rows


def run(output, split, count, seed, workers):
    done = 0
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup) as pool,
    ):
        for k, rows in enumerate(pool.map(batch, blocks(split, count, seed)), 1):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=out)
                done += len(row["cases"])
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
