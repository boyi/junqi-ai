"""Does the existing public rank predictor identify real engineer threats?"""

import argparse
import json
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import branch_cut as cut
from junqi.search.evidence import ORIGINS, Evidence
from scripts.branch_defence import ev, inputs, pairs


@torch.no_grad()
def estimate(actor, v, old, sources):
    cut.p.check(v)
    e = Evidence(v.history)
    known = cut.p.Defence(v).guard.known
    active = cut.after(v, known, old).intersection(sources)
    if not active:
        raise ValueError("expected at least one remaining route")
    prob = actor.search.distribution(e, v.history)
    # A ranking heuristic. Without-replacement assignments are dependent.
    return 1 - prod(
        1 - float(prob[ORIGINS.index(e.at[j]), 0]) for j in sorted(active)
    ), active


def run(source, fast, archive, runs):
    ev.web.setup()
    if fast:
        path, seed, n = fast
        jobs = pairs.paired.intent_plain.jobs(Path(path), int(n), int(seed))
    else:
        jobs = ev.data.jobs(archive, runs)
    base, scores, actual, estimates = [], [], [], []
    with source.open() as f:
        for job, row in zip(jobs, map(json.loads, f), strict=True):
            if (
                job[0] != row["game"]
                if fast
                else job[:2] != (row["group"], row["game"])
            ):
                raise ValueError("wrong game")
            base.append(row["base"])
            scores.append(row["base"])
            if "cut" not in row:
                continue
            t = row["at"]
            if fast:
                _, r = job
                b, h = r["initial"], r["events"]
            else:
                _, _, r, arc = job
                b = r["board"]
                h, _ = ev.baseline(r, arc)
            v = reconstruct(private_setup(b, 0), 0, r["first"], h[:t])
            old = tuple(h[t][1:3])
            sources = row["cut"]["sources"]
            p, active = estimate(ev.web.player.actor, v, old, sources)
            if p >= 0.5:
                scores[-1] = row["score"]
            # Post-game annotations only.
            at = Evidence(v.history).at
            y = int(any(b[at[i]] == -1 for i in active))
            estimates.append(p)
            actual.append(y)
            if not fast:
                print(
                    row["group"],
                    row["game"],
                    round(p, 4),
                    y,
                    row["score"] - row["base"],
                )
    if fast and len(base) != 2 * int(n):
        raise ValueError("incomplete data")
    if estimates:
        p = np.asarray(estimates)
        y = np.asarray(actual)
        print("rate", y.mean(), "Brier", np.mean((p - y) ** 2), "constant", y.var())
        print(
            "selection / true presence",
            Counter(zip((p >= 0.5).tolist(), actual, strict=True)),
        )
    print(
        "filter",
        len(base),
        Counter(scores),
        ev.web.stats.report.summary(scores, base, 2 if fast else 4),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--fast", nargs=3)
    inputs(p)
    run(**vars(p.parse_args()))
