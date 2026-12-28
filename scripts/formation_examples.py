"""Freeze single-player features before attaching any flag or mine label."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.formation import WIDTH, features
from junqi.search.evidence import Evidence
from junqi.search.joint import LAYOUTS
from junqi.search.posterior import domains, intact, layouts
from junqi.training.storage import records, save
from scripts.posterior_examples import chunks


def positions(memory, events):
    """First reachable uncertainty, first senior opportunity and first broken shield."""
    seen = set()
    for ply, event in enumerate(events):
        if memory.turn == memory.side:
            v = memory.decision()
            attacks = [
                (i, j)
                for i, j in v.actions
                if j < 10 and j not in (1, 3) and v.board[j] == -13 and not v.moved[j]
            ]
            if attacks:
                ev = Evidence(v.history)
                options = domains(ev)
                flags = {"first"}
                if not intact(options):
                    flags.add("broken")
                if any(7 <= v.board[i] <= 9 for i, _ in attacks):
                    flags.add("senior")
                if flags - seen:
                    ids = layouts(options)
                    targets = {
                        j
                        for _, j in attacks
                        if 0 < sum(j in LAYOUTS[k][1:] for k in ids) < len(ids)
                    }
                    if not any(
                        j in targets and 7 <= v.board[i] <= 9 for i, j in attacks
                    ):
                        flags.discard("senior")
                    if targets and flags - seen:
                        yield ply, v, ev, ids, targets
                        seen.update(flags)
                        if len(seen) == 3:
                            return
        memory.push(event)


def label(board, side):
    rear = board[-10:][::-1] if side else [-p for p in board[:10]]
    return LAYOUTS.index((rear.index(12), *(i for i, r in enumerate(rear) if r == 11)))


def examples(game):
    replay(game)
    for side in (0, 1):
        memory = Memory(private_setup(game["initial"], side), side, game["first"])
        for _, v, ev, ids, targets in positions(memory, game["events"]):
            x = features(v, ev)
            y = label(game["initial"], side)
            if y not in ids:
                raise ValueError("incompatible formation")
            yield x, ids, targets, y


def batch(games):
    rows = [r for g in games for r in examples(g)]
    n = len(rows)
    x = np.empty((n, 10, WIDTH), dtype=np.float32)
    if not n:
        return None
    mask = np.zeros((n, len(LAYOUTS)), dtype=bool)
    targets = np.zeros((n, 10), dtype=bool)
    labels = np.empty(n, dtype=np.int64)
    for i, (data, ids, cells, truth) in enumerate(rows):
        x[i] = data
        mask[i, list(ids)] = True
        targets[i, sorted(cells)] = True
        labels[i] = truth
    return x, mask, targets, labels


def collect(source, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for name, allowed in (("valid", [8]), ("train", range(8))):
            data = chunks(records(source / f"{name}.jsonl"), allowed)
            parts = []
            for n, part in enumerate(pool.map(batch, data), 1):
                if part is not None:
                    parts.append(part)
                if n % 64 == 0:
                    print(name, n, flush=True)
            result = [
                torch.from_numpy(np.concatenate(x)) for x in zip(*parts, strict=True)
            ]
            save(output / f"{name}.pt", result)
            print(name, len(result[-1]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    collect(**vars(p.parse_args()))
