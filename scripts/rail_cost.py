"""CPU time per additional alarm check on masked 119 controls."""

import argparse
from pathlib import Path
from time import process_time_ns

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup
from scripts.rail_eval import pe, rail


@torch.no_grad()
def run(source):
    pe.arena.search.setup()
    rows, version = pe.arena.rows(source, "134")
    actor = pe.controller(version).actor
    sample = []
    triggered = []
    for r in rows:
        mem = Memory(private_setup(r["board"], 0), 0, r["first"])
        for e in r["events"]:
            if e[0] == 0:
                v = mem.decision()
                m = tuple(e[1:3])
                start = process_time_ns()
                c = rail.propose(actor, v, m)
                elapsed = (process_time_ns() - start) / 1e6
                sample.append(elapsed)
                if c and c.accept("joint"):
                    triggered.append(elapsed)
            mem.push(e)
    for kind, x in [("all", sample), ("joint", triggered)]:
        if x:
            print(
                kind,
                len(x),
                "CPU ms [50%, 95%, 99%, max]",
                np.quantile(x, [0.5, 0.95, 0.99, 1]).round(3),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    run(**vars(p.parse_args()))
