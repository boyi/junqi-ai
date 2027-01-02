"""Additional development replays. Never mix these with the new openings."""

import argparse
from pathlib import Path

from scripts import duel208, fresh205, scan208
from scripts.fresh198 import games

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    jobs = list(fresh205.read(a.source))
    games.write(a.trace, a.workers, scan208.scan, jobs)
    games.write(a.out, a.workers, duel208.run, list(duel208.pairs(jobs, a.trace)))
