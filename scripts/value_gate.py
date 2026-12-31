"""Exploratory: does a Q veto add anything to simple tactical filters?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.search import rail_pressure
from scripts import timing_pressure
from scripts import value_report as ev

report = ev.report


def allow(x, scores):
    if x[0] < 1 / 25 or x[-2]:
        return False
    return scores is None or scores[1] - scores[0] >= -0.1


class Filter:
    def __init__(self, values):
        self.values = values

    def accept(self, mode, x, prior):
        q = self.values[prior]["tuned"] if self.values is not None else None
        return allow(x, q)


def select(r, row, values):
    return timing_pressure.decision(
        Filter(values), private_setup(r["board"], 0), r["first"], r["events"], row
    )


@torch.no_grad()
def replay(case):
    job, row, path, code = case
    net = ev.train.policy(path)

    def choose(actor, c, prior):
        return allow(
            report.timing.features(actor, c), net.values(c.root, c.old, c.move)
        ) and not rail_pressure.preserve(c.root, c.old, c.signals)

    h, y, _, bits, _ = report.search.match(job, choose)
    if (
        bits.ljust(2, "0") != code
        or h != ev.data.path(job[-1]["events"], row, code)
        or y != ev.data.outcome(row, code)
    ):
        raise ValueError("live filters disagree with offline policy")
    return job[:2], bits, y


def run(weights, output, fast, held, workers, repeat=None):
    report.arena.search.setup()
    if fast or repeat:
        items = list(
            report.quick(*(fast or repeat), *(ev.samples.TEST if fast else ev.REPEAT))
        )
    else:
        items = list(report.strong([("137", held[0])], held[1]))
    net = ev.train.policy(weights)
    base, both, plain, combined = [], [], [], []
    losses = [0, 0]
    changed = []
    games = []
    for job, row in items:
        r = job[-1]
        pred = ev.estimates(job, row, {"tuned": net})
        a, b = select(r, row, None), select(r, row, pred)
        base.append(row["base"])
        both.append(ev.data.outcome(row, "11"))
        plain.append(ev.data.outcome(row, a))
        combined.append(ev.data.outcome(row, b))
        for index, k in enumerate((a, b)):
            losses[index] += report.rail_loss(
                private_setup(r["board"], 0),
                r["first"],
                ev.data.path(r["events"], row, k),
            )
        if ev.select(pred, "tuned") != b and held:
            games.append((job, row, weights, b))
        if a != b:
            changed.append([row["game"], a, b, plain[-1], combined[-1]])
    width = 4 if held else 2
    stats = report.arena.replan_eval.summary
    out = {"veto_changes": changed, "effect": stats(combined, plain, width)}
    for i, (k, ys) in enumerate((("filter", plain), ("combined", combined))):
        out[k] = {
            **stats(ys, base, width),
            "vs_both": stats(ys, both, width),
            "rail": losses[i],
            "wdl": [ys.count(z) for z in (1, 0.5, 0)],
        }
        print(k, out[k], flush=True)
    print("effect", out["effect"], "replay", len(games), flush=True)
    if games:
        with ProcessPoolExecutor(
            workers, initializer=report.arena.search.setup
        ) as pool:
            out["replay"] = list(pool.map(replay, games))
    with output.open("x") as f:
        json.dump(out, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fast", nargs=2, type=Path)
    g.add_argument("--repeat", nargs=2, type=Path)
    g.add_argument("--held", nargs=2, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
