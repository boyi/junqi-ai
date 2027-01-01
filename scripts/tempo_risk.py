"""Post-game probability checks. Sixteen continuations per army, without mixing choices."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from junqi.search.tempo_draws import Draws
from junqi.search.tree import Simulation
from scripts import early_predict, rail_forecast, tempo_fit, tempo_paths
from scripts import reexposure_games as games

WIDTH = 16


@torch.no_grad()
def risks(actor, policy, pair):
    if len(pair) != 2:
        raise ValueError("need two independent starts")
    sims = []
    for _ in range(WIDTH):
        for b, m in pair:
            sim = Simulation(b, ())
            sim.move(m)
            sims.append(sim)
    draw = Draws(policy)
    for _ in range(7):
        draw.advance(actor, sims)
    for i, (b, _) in enumerate(pair):
        counts = [list(tempo_paths.active(b, s.prefix, 8)) for s in sims[i::2]]
        yield tuple(
            sum(a == 2 for a in side) / WIDTH for side in zip(*counts, strict=True)
        )


def known(base, model, value, log):
    _, bank = early_predict.assets(value)
    jobs = list(rail_forecast.sample(base, bank))
    with log.open() as data:
        results = [json.loads(s)["long"] for s in data]
    if len(jobs) != len(results):
        raise ValueError("incomplete sample")
    for i in range(0, len(jobs), 2):
        pair = jobs[i : i + 2]
        ps = risks(base.actor, model, [(row[3], row[4]) for row in pair])
        for job, r, (p, _) in zip(pair, results[i : i + 2], ps, strict=True):
            if tuple(r[k] for k in ("mirror", "index", "option")) != job[:3] or r[
                "fast"
            ] != rail_forecast.bombs(job[3], job[5]):
                raise ValueError("unmatched case")
            if r["full"] == 2:
                print("miss", job[:3], p)
            yield p, r["full"] == 2


def history(base, model, control):
    for rows in tempo_paths.batches(control):
        for pair in zip(rows[::2], rows[1::2], strict=True):
            starts = [(b, tuple(h[0][1:3])) for b, h in pair]
            for (b, h), probs in zip(
                pair, risks(base.actor, model, starts), strict=True
            ):
                for p, n in zip(probs, tempo_paths.active(b, h, 8), strict=True):
                    yield p, n == 2


def report(rows):
    print(
        "probability",
        len(rows),
        sum(y for p, y in rows),
        sum(p for p, y in rows),
        mean((p - y) ** 2 for p, y in rows),
    )
    for y in (True, False):
        print("actual", y, Counter(p for p, q in rows if q == y))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--case-value", type=Path)
    a = p.parse_args()
    games.ev.web.setup()
    base = games.ev.web.player
    model = tempo_fit.load(a.model)
    if a.case_value:
        report(list(known(base, model, a.case_value, a.source)))
    else:
        report(list(history(base, model, a.source)))
