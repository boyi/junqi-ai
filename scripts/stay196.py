"""Evaluate a railway-aware last-piece defence against the 194 control."""

import argparse
from pathlib import Path

from junqi.search import last_exit
from scripts import exit195
from scripts.fresh192 import games


def play(job):
    return exit195.play(job, rule=last_exit, proposal=last_exit.options)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("controls", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--earlier", choices=["192", "193"])
    p.add_argument("--changes", type=Path)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if bool(a.earlier) != bool(a.changes) or (a.confirm and a.earlier):
        p.error("supply 195 controls or --earlier and --changes together")
    jobs = (
        exit195.earlier(a.controls, a.changes, a.earlier)
        if a.earlier
        else exit195.both(a.controls, a.confirm)
    )
    games.write(a.output, a.workers, play, jobs)
