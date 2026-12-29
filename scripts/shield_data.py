"""Freeze public features before attaching the referee's label."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.shield import encode
from junqi.search.joint import LAYOUTS, MINES
from junqi.search.shield import targets
from junqi.training.storage import records
from scripts.crossed_pairs import identity
from scripts.posterior_examples import chunks


def decisions(r):
    """At most one reachable uncertain target per side in each phase."""
    seen = set()
    memory = [Memory(private_setup(r["initial"], p), p, r["first"]) for p in (0, 1)]
    for t, e in enumerate(r["events"]):
        p = e[0]
        phase = sum(t >= limit for limit in (20, 40, 70))
        if (p, phase) not in seen:
            v = memory[p].decision()
            cells = targets(v)
            if cells:
                x, allowed = encode(v.history)
                possible = MINES[allowed]
                query = torch.zeros(10, dtype=torch.bool)
                query[cells] = True
                query &= possible.any(0) & (~possible.bool()).any(0)
                if query.any():
                    seen.add((p, phase))
                    yield p, phase, v, x, allowed, query
        for m in memory:
            m.push(e)


def label(board, side):
    strip = board[-10:][::-1] if side else [-x for x in board[:10]]
    return LAYOUTS.index(
        (strip.index(12), *(i for i, x in enumerate(strip) if x == 11))
    )


def extract(group):
    data = []
    counts = torch.zeros(len(LAYOUTS))
    for r in group:
        replay(r)
        xs = list(decisions(r))
        y = [label(r["initial"], p) for p in (0, 1)]
        for k in y:
            counts[k] += 1
        for p, phase, _, x, allowed, query in xs:
            if not allowed[y[p]]:
                raise ValueError("referee label excluded")
            data.append((x, allowed, query, y[p], phase))
    return data, counts


def assemble(pool, folders, split):
    allowed = range(8) if split == "train" else [8]
    cases = []
    counts = torch.zeros(len(LAYOUTS))
    seen = set()
    for folder in folders:

        def groups(folder=folder):
            for group in chunks(records(folder / (split + ".jsonl")), allowed):
                for r in group:
                    b = r["initial"]
                    pair = tuple(
                        sorted([identity(b[30:]), identity([-x for x in b[:30][::-1]])])
                    )
                    if pair in seen:
                        raise ValueError("duplicate board")
                    seen.add(pair)
                yield group

        for j, (batch, histogram) in enumerate(pool.map(extract, groups()), 1):
            cases.extend(batch)
            counts += histogram
            if j % 32 == 0:
                print(split, len(cases), flush=True)
    x, mask, query, y, phase = zip(*cases, strict=True)
    print(split, len(seen), len(cases), flush=True)
    return (
        torch.stack(x),
        torch.stack(mask),
        torch.stack(query),
        torch.tensor(y),
        torch.tensor(phase),
        counts,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for split in ("valid", "train"):
            data = assemble(pool, args.folders, split)
            torch.save(data, args.output / (split + ".pt"))
