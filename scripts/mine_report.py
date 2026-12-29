"""Matched probability errors and controlled attacker changes, clustered by board."""

import argparse
from pathlib import Path

import numpy as np

from junqi.models.mine_calibration import risk
from junqi.training.storage import records
from scripts.fit_mine import fit


def bounds(ids, metrics, nboards, seed=81102):
    # Resample entire games and their counterparts together, including boards
    # with zero eligible moves. Recompute the ratio on each resample.
    counts = np.bincount(ids, minlength=nboards)
    totals = np.column_stack(
        [np.bincount(ids, weights=x, minlength=nboards) for x in metrics.T]
    )
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(60):
        group = rng.integers(nboards, size=(500, nboards))
        n = counts[group].sum(axis=1)
        values.append(totals[group].sum(axis=1)[n > 0] / n[n > 0, None])
    return np.quantile(np.concatenate(values), [0.025, 0.975], axis=0)


def predict(x, w):
    return risk(w, x["prob"], x["j"], x["t"])


def observations(rows):
    for i, row in enumerate(rows):
        for first, game in enumerate(row["pair"]):
            for x in game:
                yield (i, first, x["t"]), x


def report(rows, weights):
    for tag in ("first", "played", "available", "alt"):
        items = [
            (k[0], x)
            for k, x in observations(rows)
            if x[tag] and (tag == "first" or x["played"])
        ]
        if not items:
            print(tag, 0)
            continue
        ids, xs = zip(*items, strict=True)
        y = np.array([x["mine"] for x in xs], dtype=float)
        p = np.array(
            [
                [
                    *x["prob"],
                    predict(x, weights["first"]),
                    predict(x, weights["played"]),
                ]
                for x in xs
            ]
        )
        brier = (y[:, None] - p) ** 2
        q = np.clip(p, 1e-9, 1 - 1e-9)
        loss = -(y[:, None] * np.log(q) + (1 - y[:, None]) * np.log1p(-q))
        print(tag, len(xs), "boards", len(set(ids)), "mines", int(y.sum()))
        print(
            "expected",
            p.sum(0).round(3),
            "Brier",
            brier.mean(0).round(6),
            "log",
            loss.mean(0).round(6),
        )
        delta = brier[:, 3:] - brier[:, :3]
        ci = bounds(ids, delta, len(rows))
        print(
            "delta", delta.mean(0).round(6), "lo", ci[0].round(6), "hi", ci[1].round(6)
        )


def effects(rows, weights, results):
    truth = {(i, f, t): x for (i, f, t), x in observations(rows) if x["alt"]}
    outcomes = {}
    for r in results:
        key = tuple(r["key"])
        if key in outcomes or key not in truth:
            raise ValueError("unexpected branch")
        outcomes[key] = r["line"]["score"] - r["base"]
    if outcomes.keys() != truth.keys():
        raise ValueError("missing branch")
    for tag, condition in (("all", None), ("mine", True), ("other", False)):
        for model in ("all", "single", "joint", "active"):
            keep = []
            for k, x in truth.items():
                if condition is not None and x["mine"] != condition:
                    continue
                p = {
                    "all": 1,
                    "single": x["prob"][0],
                    "joint": x["prob"][1],
                    "active": predict(x, weights["played"]),
                }
                if p[model] >= 0.30:
                    keep.append(k)
            if not keep:
                continue
            d = np.array([outcomes[k] for k in keep])
            lo, hi = bounds([k[0] for k in keep], d[:, None], len(rows))
            print(
                tag,
                model,
                len(d),
                sum(truth[k]["mine"] for k in keep),
                int((d > 0).sum()),
                int((d < 0).sum()),
                d.sum(),
                np.round([d.mean(), lo[0], hi[0]], 4),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("validation", type=Path, nargs="*")
    parser.add_argument("--endings", type=Path)
    args = parser.parse_args()
    weights = fit(args.dev)
    if args.endings:
        effects(list(records(args.dev)), weights, records(args.endings))
    for path in args.validation:
        print(path.stem)
        report(list(records(path)), weights)
