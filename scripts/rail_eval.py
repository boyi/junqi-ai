"""Paired play for a remote engineer's newly opened railway."""

import argparse
from dataclasses import asdict
from pathlib import Path

from junqi.search import rail_alarm as rail
from scripts import partition_eval as pe


def describe(c):
    return {
        "at": len(c.root.history),
        "old": list(c.old),
        "new": list(c.move),
        "signals": [asdict(s) for s in c.signals],
        "holds_three": c.holds_three,
    }


def compare(job):
    return pe.compare(job, strategy=rail, describe_plan=describe)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    pe.ev.inputs(p)
    p.add_argument("--workers", type=int, default=3)
    pe.run(**vars(p.parse_args()), evaluate=compare)
