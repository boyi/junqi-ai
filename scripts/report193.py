"""Score one decision, holding the earlier and later policy fixed in all branches."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cost193, gate193, once192, report192
from scripts.fresh192 import games


def scored(job, trial):
    i, r, o = job
    line = once192.validate(i, r, o)
    if i != trial["game"]:
        raise ValueError("wrong game")
    base, hedge = r["score"], o["score"]
    if not o["entries"]:
        if trial != {"game": i}:
            raise ValueError("unexpected decision")
        return [base] * 4, []
    q = trial["quote"]
    t = q["ply"]
    if (
        o["entries"] != [t]
        or r["events"][t][1:3] != q["old"]
        or line[t][1:3] != q["new"]
    ):
        raise ValueError("wrong comparison")
    panels = [cost193.Panel(**p) for p in q["panels"]]
    if len(panels) != 2 or any(
        not 0 <= p.engineers <= cost193.tempo.DRAWS
        or abs(p.gain_if_true) > p.engineers
        or abs(p.gain_if_false) > cost193.tempo.DRAWS - p.engineers
        for p in panels
    ):
        raise ValueError("invalid paired gains")
    pooled = hedge if cost193.accepts(panels) else base
    robust = hedge if cost193.robust(panels) else base
    if trial["score"] != robust:
        raise ValueError("inconsistent score")
    return [base, hedge, pooled, robust], panels


def table(values):
    a = np.array(values)
    blocks = a.reshape(-1, 4, 4).mean(axis=1)
    rng = np.random.default_rng(193)
    draws = blocks[rng.integers(len(blocks), size=(10000, len(blocks)))].mean(axis=1)
    for i, label in enumerate(("191", "hedge", "pooled", "robust")):
        y = a[:, i]
        print(
            label,
            *(int(np.sum(y == s)) for s in (1, 0.5, 0)),
            "points",
            y.sum(),
            "rate",
            y.mean(),
            "CI",
            np.quantile(draws[:, i], [0.025, 0.975]),
            "paired CI",
            np.quantile(draws[:, i] - draws[:, 0], [0.025, 0.975]),
        )


def exchange(controls):
    """Two games at the same opening and same starting army, with policies exchanged."""
    if len(controls) % 4:
        raise ValueError("incomplete block")
    for i in range(0, len(controls), 4):
        for a, b in ((i, i + 3), (i + 1, i + 2)):
            r, s = controls[a], controls[b]
            army, first, line = games.orient(s["board"], s["first"], s["events"], 1)
            if (army, first) != (r["board"], r["first"]):
                raise ValueError("different board or first army")
            delta = r["score"] + s["score"] - 1
            same = line == r["events"]
            if same and delta:
                raise ValueError("same game, inconsistent score")
            yield same, delta


def report(jobs, results, earlier=False, identities=False):
    counts = np.zeros(3, int)
    rows = []
    controls = []
    proposals = {}
    for job, trial in zip(jobs, results, strict=True):
        scores, panels = scored(job, trial)
        rows.append(scores)
        controls.append(job[1])
        if panels:
            proposals[job[0]] = trial["quote"]["ply"]
            counts += [1, cost193.accepts(panels), cost193.robust(panels)]
            print(job[0], [p.gain for p in panels], scores)
    if identities:
        # Referee labels are computed only after all proposals and scores are frozen.
        games.ev.web.setup()
        for i, r in enumerate(controls, 1):
            if i in proposals:
                print("postgame", i, report192.alert(r, proposals[i]))
    print("changes", counts)
    table(rows)
    if not earlier:
        pairs = list(exchange(controls))
        print("same lines", sum(same for same, _ in pairs), "of", len(pairs))
        for delta in (-1, -0.5, 0, 0.5, 1):
            print("pair delta", delta, sum(d == delta for _, d in pairs))
        for layout in ("screen", "reserve", "random"):
            y = [r["score"] for r in controls if r["layout"] == layout]
            print(layout, *(y.count(z) for z in (1, 0.5, 0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("offers", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--earlier", action="store_true")
    p.add_argument("--identities", action="store_true")
    a = p.parse_args()
    with a.results.open() as src:
        report(
            gate193.jobs(a.source, a.offers, a.earlier),
            map(json.loads, src),
            a.earlier,
            a.identities,
        )
