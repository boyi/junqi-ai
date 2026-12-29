"""Out-of-sample errors for the first reachable, uncertain rear cells in each phase."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import replay
from junqi.models.engagement import posterior
from junqi.models.policy import load_actor
from junqi.models.shield import STATIC, distribution, restore
from junqi.search.evidence import Evidence
from junqi.search.habits import forecast
from junqi.search.joint import MINES, NEAR, SHIELD
from junqi.search.shield import prior
from junqi.training.storage import records
from scripts.afterstate_pairs import load
from scripts.crossed_pairs import FAMILIES, SEED, boards
from scripts.shield_data import decisions, label

names = ["equal", "opening", "053", "061", "static", "077"]


@torch.no_grad()
def data(folder, base, weights, ablation, *, seed=SEED, blocks=8):
    a = load_actor(base).search
    full, static = restore(load(weights)), restore(load(ablation))
    if not torch.equal(full.prior, static.prior):
        raise ValueError("expected the same opening prior")
    for n, (red, black, i, j, b) in enumerate(boards(seed, blocks)):
        path = folder / f"{i:03}" / f"{j:03}.jsonl"
        for first, g in zip((0, 1), records(path), strict=True):
            if (
                g["initial"] != b
                or g["first"] != first
                or g["players"] != ["base", "base"]
            ):
                raise ValueError("unexpected control board, initiative or seats")
            replay(g)
            for p, phase, v, x, valid, query in decisions(g):
                e = Evidence(v.history, stable_sampling=True)
                mask = valid[None]
                mini = x.clone()
                mini[:, STATIC:] = 0
                old = posterior(a, v, e, a.distribution(e, v.history))[:10, 10].double()
                predictions = [
                    valid.double() / valid.sum(),
                    prior(full, e),
                    forecast(a.formation, v, e, a.habit),
                    static(mini[None], mask)[0].double().softmax(0),
                    distribution(full, v.history),
                ]
                for q in predictions:
                    assert (
                        q.min() >= 0
                        and q[~valid].sum() == 0
                        and abs(float(q.sum()) - 1) < 1e-6
                    )
                m = [q @ MINES.double() for q in predictions]
                m.insert(3, old)
                # Referee attached only after all six predictions are fixed.
                y = label(b, p)
                assert valid[y]
                yield {
                    "n": n,
                    "first": first,
                    "side": p,
                    "phase": phase,
                    "ply": len(v.history) + 1,
                    "family": (black if p == 0 else red),
                    "y": y,
                    "cells": query.nonzero().flatten().tolist(),
                    "probs": torch.stack(m)[:, query].tolist(),
                    "full": [float(q @ SHIELD.double()) for q in predictions],
                    "near": int(NEAR[y]),
                    "flag": (-12 in v.board),
                    "nll": [round(-float(q[y].log()), 8) for q in predictions],
                }


def report(rows, layout_count):
    assert len({(r["n"], r["first"], r["side"], r["phase"]) for r in rows}) == len(rows)
    samples = []
    for r in rows:
        for k, c in enumerate(r["cells"]):
            samples.append(
                (
                    r["n"],
                    r["phase"],
                    r["family"],
                    r["flag"],
                    int(MINES[r["y"], c]),
                    [q[k] for q in r["probs"]],
                )
            )
    if not samples:
        raise ValueError("no reachable targets")
    ids, stage, kind, flag, y, p = map(np.asarray, zip(*samples, strict=True))
    err = (p - y[:, None]) ** 2
    print(names)
    print("decisions and targets", len(rows), len(samples), len(set(ids)))

    def group(name, ix):
        if not ix.any():
            return
        print(
            name,
            len(p[ix]),
            int(y[ix].sum()),
            "expected",
            p[ix].sum(0).round(2).tolist(),
            "error",
            err[ix].mean(0).round(6).tolist(),
        )

    group("all", ids >= 0)
    for family in FAMILIES:
        group(family, kind == family)
    for i in range(4):
        group("phase" + str(i), stage == i)
    for f in (True, False):
        group("flag" + str(f), flag == f)
    # Compare micro error over cells, with cluster resampling over boards.
    count = np.bincount(ids, minlength=layout_count)
    indices = np.random.default_rng(773421).integers(
        layout_count, size=(30000, layout_count)
    )
    den = count[indices].sum(1)
    for i, k in enumerate(names[:-1]):
        totals = np.bincount(
            ids, weights=err[:, -1] - err[:, i], minlength=layout_count
        )
        boot = totals[indices].sum(1)[den > 0] / den[den > 0]
        print(
            "077 minus",
            k,
            round(float(totals.sum() / count.sum()), 7),
            np.quantile(boot, [0.025, 0.975]).round(7).tolist(),
        )
    shield = np.array([z["full"] for z in rows])
    truth = np.asarray([z["near"] == 3 for z in rows])[:, None]
    print("intact Brier (skip 061)", ((shield - truth) ** 2).mean(0).round(6).tolist())
    print("CE (skip 061)", np.array([z["nll"] for z in rows]).mean(0).round(6).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("control", "base", "weights", "ablation", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--blocks", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = list(
        data(
            args.control,
            args.base,
            args.weights,
            args.ablation,
            seed=args.seed,
            blocks=args.blocks,
        )
    )
    report(rows, 16 * args.blocks)
    with args.output.open("x") as out:
        for row in rows:
            print(json.dumps(row), file=out)
