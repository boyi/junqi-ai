"""Post-hoc probes. Test a missed opportunity in each remaining direct loss."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from junqi.envs.game import Action, View, private_setup, reconstruct
from scripts import rail_misses
from scripts.continuation_study import cell
from scripts.rail_eval import pe, rail

CASES = ((31, 43), (32, 38), (71, 57))


@dataclass(frozen=True)
class Probe:
    root: View
    old: Action
    move: Action
    risks: tuple

    def accept(self, mode):
        return mode == "wide" and bool(self.risks)


def consider(actor, v, old):
    """Allow a route opened by us alone or in just one combat outcome."""
    rail.check(v)
    if old not in v.actions:
        raise ValueError("illegal move")
    d = rail.Defence(v)
    known = d.guard.known
    boards = rail.after(v, old, known)
    gate = v.board.index(12) - 5
    risks = []
    for k, support in sorted(known.items()):
        if k >= 30 or k == old[1] or 1 not in support or len(support) == 1:
            continue
        n = sum(rail.direct(b, k, gate, known) for b in boards)
        if n:
            risks.append((k, n, len(boards)))
    if not risks or d.check([old], 2, True):
        return None
    safe = rail.screen(v, old, d.check(v.actions, 2, True))
    if not safe:
        return None
    longer = d.check(sorted(safe), 3, True)
    return Probe(v, old, rail.pick(actor, v, longer or safe), tuple(risks))


@torch.no_grad()
def test_case(job):
    i, t, version, r = job
    h = r["events"]
    v = reconstruct(private_setup(r["board"], 0), 0, r["first"], h[:t])
    c = consider(pe.controller(version).actor, v, tuple(h[t][1:3]))
    if not c or not rail_misses.rail_check.ck.guard(v, c.move):
        raise ValueError("missing independent defence")
    _, actual, _, line, score = pe.play(
        version, r, "wide", {t: c}, strategy=rail_misses.Probe(c)
    )
    if (
        actual != c
        or len(h) != t + 4
        or h[-1][3] != 4
        or h[-3][1] not in {k for k, _, _ in c.risks}
    ):
        raise ValueError("different case")
    return (
        i,
        t + 1,
        c.risks,
        tuple(map(cell, c.move)),
        score,
        len(line),
        [(cell(a), cell(b), z) for _, a, b, z, *_ in line[t : t + 5]],
    )


def run(source, workers):
    pe.arena.search.setup()
    rows, version = pe.arena.rows(source, "135")
    jobs = [(i, ply - 1, version, rows[i - 1]) for i, ply in CASES]
    with ProcessPoolExecutor(workers, initializer=pe.arena.search.setup) as pool:
        for row in pool.map(test_case, jobs):
            print(*row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
