"""Disjoint openings and frozen 191 controls, always replayed with both seat assignments."""

import argparse
from pathlib import Path

from scripts import field208, field209, field210, fresh202, fresh204, fresh205
from scripts.fresh198 import fresh192, games

SEEDS = (4501211, 4502211)


def schedule():
    rows = []
    seen = set()
    for seed in SEEDS:
        for _, b, first in fresh202.schedule(seed):
            if first == 0:
                halves = fresh192.check.layout(b)
                if seen & halves:
                    raise ValueError("duplicate test formation")
                seen.update(halves)
            rows.append((len(rows) // 2, b, first))
    for seed in (*field208.PREVIOUS, field208.SEED, field209.SEED, *field210.SEEDS):
        if any(seen & fresh192.check.layout(b) for _, b, _ in fresh202.openings(seed)):
            raise ValueError("previously used layout")
    if len(seen) != 144 or len(rows) != 144:
        raise ValueError("incorrect batch size")
    return rows


def source(path, dev=False):
    if not dev:
        yield from field208.perspectives(path, schedule())
        return
    offset = 0
    for number, seeds in (
        (208, (field208.SEED,)),
        (209, (field209.SEED,)),
        (210, field210.SEEDS),
    ):
        tasks = []
        for seed in seeds:
            for _, b, f in fresh202.openings(seed):
                tasks.append((len(tasks) // 2, b, f))
        for key, *row in field208.perspectives(path / str(number) / "control", tasks):
            n, f, seat = key
            yield (n + offset, f, seat), *row
        offset += len(tasks) // 2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    rows = schedule()
    fresh204.validate(rows, a.archive)
    games.write(a.out, a.workers, fresh205.run, rows)
    print(len(list(field208.perspectives(a.out, rows))), "checked views")
