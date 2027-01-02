"""Compare on full 194 controls. Screen all decisions before using any results."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup
from junqi.models import gate_return
from junqi.search import gate_trade
from scripts import exit195, pairs197, rail194
from scripts.fresh192 import games


def source(args):
    if args.changes:
        if args.batch not in ("192", "193"):
            raise ValueError("only earlier batches require a changes file")
        yield from exit195.earlier(args.controls, args.changes, args.batch)
    else:
        if args.batch not in ("first", "confirm"):
            raise ValueError("missing changes file")
        yield from exit195.both(args.controls, args.batch == "confirm")


def jobs(args):
    for i, r, s, rival in source(args):
        b, f, h = games.orient(r["board"], r["first"], r["events"], s)
        y = 1 - r["score"] if s else r["score"]
        k = pairs197.screen(private_setup(b, 0), f, h)
        if k is not None:
            yield ((args.batch, i, s), b, f, h, y, k), rival, args.mode


def play(job):
    row, rival, mode = job

    def player():
        return rail194.Record().player

    def opponent():
        return games.ev.web.player if rival else player()

    accept = (
        gate_return.Model.load()
        if mode == "fit"
        else gate_trade.preserve_attack
        if mode == "protected"
        else None
    )
    selector = (
        gate_return.select if mode in ("search", "protected") else gate_trade.propose
    )
    return pairs197.compare(row, player, opponent, accept, selector)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", choices=["192", "193", "first", "confirm"])
    p.add_argument("controls", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--changes", type=Path)
    p.add_argument(
        "--mode", choices=["prior", "fit", "search", "protected"], default="search"
    )
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, play, jobs(a))
