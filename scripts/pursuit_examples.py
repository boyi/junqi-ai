"""Public selection and attack constraints, then offline referee labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Game, opportunities

from junqi.envs.game import Memory, private_setup
from junqi.models.pursuit import conditions, encode, mask, routes
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.training.storage import records
from scripts.posterior_examples import chunks


def positions(row):
    mem = [Memory(private_setup(row["initial"], p), p, row["first"]) for p in (0, 1)]
    counts = [0, 0]
    last = [-10, -10]
    for t, event in enumerate(row["events"]):
        p = event[0]
        if -12 in mem[p].board and t - last[p] >= 6 and counts[p] < 3:
            v = mem[p].decision()
            proposals = routes(v)
            if proposals:
                counts[p] += 1
                last[p] = t
                yield t, p, v, proposals
        for m in mem:
            m.push(event)


def labels(board, v, actions):
    facts = opportunities([board], v.quiet, actions)
    return [
        int(
            (not board[j] or combat(board[i], -board[j]) == 1)
            and (s[0] or s[3] or s[4])
        )
        for (i, j), s in zip(actions, facts, strict=True)
    ]


def examples(row):
    game = Game(row["initial"], row["first"])
    k = 0
    for t, p, v, actions in positions(row):
        ev = Evidence(v.history)
        x = encode(ev, v)
        queries = [mask(conditions(v, ev, m)) for m in actions]
        truth = [
            (row["initial"][59 - i] if p else -row["initial"][i]) - 1 for i in ORIGINS
        ]
        while k < t:
            event = row["events"][k]
            if game.step(tuple(event[1:3])) != list(event):
                raise ValueError("bad replay")
            k += 1
        board, turn, q = game.get_global_state()
        if p:
            board = [-z for z in board[::-1]]
        if (
            p != turn
            or q != v.quiet
            or any(not a[y] for a, y in zip(x, truth, strict=True))
        ):
            raise ValueError("bad state")
        for action, query, y in zip(
            actions, queries, labels(board, v, actions), strict=True
        ):
            if y != all(r[b] for r, b in zip(query, truth, strict=True)):
                raise ValueError("constraint/referee mismatch")
            yield x, truth, query, y, [row["game"], t, p, *action]


def batch(rows):
    result = [sample for row in rows for sample in examples(row)]
    if result:
        return [
            np.asarray(a, dtype=dtype)
            for a, dtype in zip(
                zip(*result, strict=True),
                (np.float32, np.uint8, np.uint8, np.uint8, np.int64),
                strict=True,
            )
        ]


def collect(data, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for split, allowed in [("valid", [8]), ("train", range(8))]:
            work = chunks(records(data / (split + ".jsonl")), allowed)
            results = []
            for i, part in enumerate(pool.map(batch, work), 1):
                if part:
                    results.append(part)
                if i % 64 == 0:
                    print(split, i, len(results), flush=True)
            payload = {
                name: torch.from_numpy(np.concatenate(a))
                for name, a in zip(
                    ("x", "ranks", "mask", "win", "index"),
                    zip(*results, strict=True),
                    strict=True,
                )
            }
            print(split, payload["x"].shape, payload["win"].sum().item(), flush=True)
            torch.save(payload, out / (split + ".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    collect(**vars(p.parse_args()))
