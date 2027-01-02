"""Audit eligible quiet turns with two disjoint groups of five search draws."""

import argparse
from dataclasses import asdict
from pathlib import Path

from junqi.search import sample208 as policy
from scripts import archive204, field208, fresh202, fresh206
from scripts.fresh198 import games, player


def source(path, dev):
    seed = fresh206.SEED if dev else field208.SEED
    return field208.perspectives(path, fresh202.openings(seed))


def scan(job):
    key, b, f, h, _ = job
    rows = []
    for k, v, m in archive204.decisions(b, f, h):
        if not policy.available(v, m):
            continue
        p = policy.panel(player().actor, v, m, n=10)
        if p:
            rows.append(dict(ply=k + 1, original=m, **asdict(p)))
    return {"key": key, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.out, a.workers, scan, list(source(a.path, a.dev)))
