"""After inspecting 134b, force the sole two-turn defence on two missed endings."""

import argparse
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from scripts import rail_check
from scripts.continuation_study import cell
from scripts.rail_eval import pe, rail


class Probe:
    MODES = ("wide",)

    def __init__(self, c):
        self.c = c

    def propose(self, actor, v, old):
        if self.c.root == v:
            if self.c.old != old:
                raise ValueError("different baseline move")
            return self.c


@torch.no_grad()
def run(source):
    pe.arena.search.setup()
    rows, version = pe.arena.rows(source, "134b")
    for i in (31, 64):
        r = rows[i - 1]
        h = r["events"]
        t = len(h) - 4
        v = reconstruct(private_setup(r["board"], 0), 0, r["first"], h[:t])
        old = tuple(h[t][1:3])
        d = rail.Defence(v)
        (move,) = d.check(v.actions, 2, True)
        c = rail.Plan(
            v, old, move, rail.signals(d, old), bool(d.check([move], 3, True))
        )
        if c.accept("joint") or not c.accept("wide") or d.check([old], 2, True):
            raise ValueError("unexpected tactical premise")
        _, actual, _, line, score = pe.play(
            version, r, "wide", {t: c}, strategy=Probe(c)
        )
        if actual != c or not rail_check.verify(c, r["board"])["real"]:
            raise ValueError("different intervention or missing engineer")
        print(
            i,
            t + 1,
            move in d.guard.hangs,
            score,
            len(line),
            [(cell(a), cell(b), z) for _, a, b, z, *_ in line[t : t + 8]],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    run(**vars(p.parse_args()))
