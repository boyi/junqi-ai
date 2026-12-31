"""Post-hoc guard: keep the base policy if the first rescue has only one source."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import partition_report as report

pe = report.pe
arena = pe.arena


def single(v):
    return len({i for i, _ in v.actions}) == 1


class Player(report.window.Player):
    def __init__(self, base):
        super().__init__(base)
        self.veto = None

    def step(self, own, side, first, events, pending=None):
        if self.veto is not None:
            return self.base.step(own, side, first, events, pending)
        move, post = super().step(own, side, first, events, pending)
        c = self.change
        if c and len(c.root.history) == len(events) and single(c.root):
            # The underlying step already supplied exactly this move and post.
            self.veto = c
            self.change = None
            return rotate(c.old, side), post
        return move, post


@torch.no_grad()
def confirm(job):
    version, r, t = job
    result = []
    for seat in (0, 1):
        p = Player(pe.controller(version))
        h, s = arena.play(p, r["board"], r["first"], seat)
        if (
            p.change
            or p.veto is None
            or len(p.veto.root.history) != t
            or h != r["events"]
            or s != r["score"]
        ):
            raise ValueError("guard changed control")
        result.append(p.veto)
    if result[0] != result[1]:
        raise ValueError("different single-source decision after rotation")
    return t


def evaluate(runs, primary, extended):
    # A validated window run is unchanged until the sole gate in Player.step.
    # On a veto, replay both seats from the opening to check the unchanged suffix.
    data = defaultdict(list)
    todo = []
    for (g, i, version, r), d, z in report.games(runs, primary, extended):
        if any((x["group"], x["game"]) != (g, i) for x in (d, z)):
            raise ValueError("different game")
        t = d["trials"].get("belief", {}).get("at")
        if t != z.get("at"):
            raise ValueError("inconsistent window")
        after = r["score"]
        change = veto = False
        if t is not None:
            own = private_setup(r["board"], 0)
            v = reconstruct(own, 0, r["first"], r["events"][:t])
            if single(v):
                veto = True
                todo.append((version, r, t))
                print("veto", g, i, t + 1, flush=True)
            else:
                change = True
                after = report.score(r, report.path(r, z))
                if after != z["score"]:
                    raise ValueError("incorrect score")
        data["fresh" if g == "132" else version].append(
            (r["score"], after, change, veto)
        )
    return todo, data


def run(runs, primary, extended, output, workers):
    arena.search.setup()
    todo, data = evaluate(runs, primary, extended)
    with ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool:
        if list(pool.map(confirm, todo)) != [t for _, _, t in todo]:
            raise ValueError("incomplete replay")
    stats = {}
    for k, rows in data.items():
        base, scores, changes, vetoes = zip(*rows, strict=True)
        stats[k] = {
            **arena.replan_eval.summary(scores, base, 4),
            "changed": sum(changes),
            "vetoed": sum(vetoes),
            "wdl": [scores.count(a) for a in (1, 0.5, 0)],
        }
        print(k, stats[k])
    with output.open("x") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    for name in ("primary", "extended", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
