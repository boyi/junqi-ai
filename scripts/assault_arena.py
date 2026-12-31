"""Play the learned policy from the opening in both physical seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Batch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.assault import attack, choose, restore
from junqi.models.policy import encode
from junqi.training.games import Table
from scripts import assault_games as games
from scripts.formation_arena import points
from scripts.formation_eval import verify

LIMITS = (0, 1, 3)


def setup(path):
    global model
    games.setup()
    model = restore(json.loads(path.read_text()))


@torch.no_grad()
def play(group, seat):
    """Limits count opportunities, including decisions to keep the original."""
    actor = games.arena.players["plain"]
    tables, limits = [], []
    for _, _, b in group:
        for first in (0, 1):
            for limit in LIMITS:
                board = [-r for r in b[::-1]] if seat else b.copy()
                roles = ("base", "candidate") if seat else ("candidate", "base")
                tables.append(Table(len(tables), board, first ^ seat, roles))
                limits.append(limit)
    env = Batch([(t.initial, t.first) for t in tables])
    memories = [
        [Memory(private_setup(t.initial, k), k, t.first) for k in (0, 1)]
        for t in tables
    ]
    decisions = [[] for t in tables]
    active = list(range(len(tables)))
    while active:
        turns = [t[0] for t in env.decisions(active)]
        views = [memories[k][p].decision() for k, p in zip(active, turns, strict=True)]
        logits = actor(encode(views, informed=True))
        primary = logits.argmax(1).tolist()
        picked = []
        for idx, (k, p, v, top) in enumerate(
            zip(active, turns, views, primary, strict=True)
        ):
            action = v.actions[top]
            if p == seat and len(decisions[k]) < limits[k] and attack(v, action):
                prior = logits[idx, : len(v.actions)].softmax(0).tolist()
                selected, used = choose(v, prior, games.nets, model)
                if used:
                    decisions[k].append((len(tables[k].events), selected != top))
                    action = v.actions[selected]
            picked.append((k, rotate(action, p)))
        for k, (event, result) in zip(active, env.step(picked), strict=True):
            tables[k].events.append(event)
            tables[k].result = result
            for m in memories[k]:
                m.push(event)
        active = [k for k in active if tables[k].result is None]
    return [(t.record(), d) for t, d in zip(tables, decisions, strict=True)]


def losses(row):
    """Post-game only. Check high officers lost to an actual mine, anywhere."""
    board = row["initial"].copy()
    lost = 0
    for p, i, j, outcome, *_ in row["events"]:
        if p == 0 and 7 <= board[i] <= 9 and board[j] == -11:
            if outcome != 2:
                raise ValueError("invalid mine result")
            lost += 1
        if outcome != 2:
            board[j] = 0 if outcome == 3 else board[i]
        board[i] = 0
    return lost


def fingerprint(board):
    return sha256(bytes(r + 12 for r in board)).hexdigest()


def batch(group):
    rows = []
    for (a, d), (b, e) in zip(play(group, 0), play(group, 1), strict=True):
        verify(a, b)
        if d != e:
            raise ValueError("rotated choices changed")
        replay(a)
        rows.append([points(a), losses(a), d])
    stride = len(LIMITS)
    return [
        {
            "n": n,
            "families": families,
            "setup": fingerprint(board),
            "first": f,
            "outcomes": rows[t * stride : (t + 1) * stride],
        }
        for t, (n, families, board, f) in enumerate(
            (n, names, board, f) for n, names, board in group for f in (0, 1)
        )
    ]


def summary(rows):
    # Resample entire opening pairs. Rotations never enter the sample size.
    if not rows or len(rows) % 2:
        raise ValueError("unpaired results")
    for n, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        if (
            a["n"] != n
            or b["n"] != n
            or a["setup"] != b["setup"]
            or (a["first"], b["first"]) != (0, 1)
        ):
            raise ValueError("missing initiative")
    entries = [r["outcomes"] for r in rows]
    ref = np.array([r[0][0] for r in entries])
    rng = np.random.default_rng(12399)
    for k, limit in enumerate(LIMITS):
        scores = np.array([r[k][0] for r in entries])
        delta = (scores - ref).reshape(-1, 2).mean(1)
        draws = np.concatenate(
            [rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)]
        )
        print(
            limit,
            [int((scores == s).sum()) for s in (1, 0.5, 0)],
            float(scores.mean()),
            sum(r[k][1] for r in entries),
            int((scores > ref).sum()),
            int((scores < ref).sum()),
            float(delta.mean()),
            np.quantile(draws, [0.025, 0.975]).round(5),
            flush=True,
        )


def run(net, output, split, count, seed, workers):
    rows = []
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(net,)) as pool,
    ):
        for block in pool.map(batch, games.blocks(split, count, seed)):
            rows.extend(block)
            for row in block:
                print(json.dumps(row), file=out)
            out.flush()
            if len(rows) % 512 == 0:
                print(len(rows), flush=True)
    summary(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
