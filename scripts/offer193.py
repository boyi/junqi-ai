"""Find the first available hedge before knowing whether it will help."""

import argparse
from pathlib import Path

from scripts import conditional192, cross193, once192
from scripts.fresh192 import games


def play(job):
    return conditional192.run(job, once192.Once)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    games.write(
        args.output, args.workers, play, enumerate(cross193.read(args.source), 1)
    )
