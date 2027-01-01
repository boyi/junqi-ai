"""Train on 117 paired forks, retain all games in validation and count seats once."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.models import outlast
from junqi.models import paired_reserve as model
from junqi.search import paired_reserve as sim
from scripts import outlast_report as prev
from scripts.replan_eval import summary

GROUPS = {
    "train": prev.GROUPS["train"],
    "history": prev.GROUPS["held"] + prev.GROUPS["new"],
    "fresh": ("150",),
}


def check_layouts():
    sets = []
    for groups in GROUPS.values():
        armies = {
            a for _, _, b, _ in prev.schedule(groups) for a in prev.check.layout(b)
        }
        if len(armies) != 3 * sum(prev.SCHEDULE[g][1] for g in groups):
            raise ValueError("repeated opening")
        sets.append(armies)
    prev.check.separate(*sets)
    return list(map(len, sets))


def read(source):
    with source.open() as f:
        return list(map(json.loads, f))


def unpack(rows):
    pairs = []
    for a, b, low, taken, old, new in rows:
        if (
            a not in (0, 0.5, 1)
            or b not in (0, 0.5, 1)
            or type(low) is not bool
            or type(taken) is not bool
        ):
            raise ValueError("bad paired outcome")
        if any(e and (len(e) != 6 or e[0] != 1) for e in (old, new)):
            raise ValueError("invalid reply")
        pairs.append(
            (
                sim.Result(a, low, taken, tuple(old)),
                sim.Result(b, False, False, tuple(new)),
            )
        )
    return sim.stats(pairs)


def load(files, parts):
    source, features, labels, draws = files
    groups = [g for part in parts for g in GROUPS[part]]
    splits = {k: [] for k in parts}
    stream = iter(read(draws))
    with source.open() as f:
        for key, g, x, r in zip(
            prev.schedule(groups),
            map(json.loads, f),
            read(features),
            read(labels),
            strict=True,
        ):
            name, n, _b, _first = key
            if (
                key != (g["group"], g["game"], g["board"], g["first"])
                or any(
                    (m["group"], m["game"], m["base"]) != (name, n, g["score"])
                    for m in (x, r)
                )
                or x.get("at") != r.get("at")
            ):
                raise ValueError("unmatched control")
            if "at" in r:
                d = next(stream, None)
                if not d or any(r[k] != d[k] for k in ("group", "game", "at", "offer")):
                    raise ValueError("mismatched forecast")
                if x["x"][:2] != [r["risk"], r["short"]] or x["score"] != r["original"]:
                    raise ValueError("wrong archived features")
                r.update(
                    x=x["x"],
                    sims=d,
                    fast=unpack(d["fast"]),
                    searched=unpack(d["searched"]),
                )
            part = next(part for part in parts if name in GROUPS[part])
            splits[part].append(r)
    if next(stream, None) is not None:
        raise ValueError("unmatched forecast")
    return splits


def paired(rows):
    return np.array([[r["fast"][0], r["searched"][0]] for r in rows])


def fit(rows):
    if any(r["group"] not in GROUPS["train"] for r in rows):
        raise ValueError("training split only")
    active = [r for r in rows if "at" in r]
    y = np.array([r["score"] - r["base"] for r in active])
    x = paired(active)
    weights = {"calibrated": model.fit(x, y).tolist()}
    for k, label in (
        ("single", y),
        ("distill-fast", x[:, 0]),
        ("distill-search", x[:, 1]),
    ):
        weights[k] = outlast.fit([r["x"] for r in active], label).tolist()
    return weights


def reply_error(replies, actual):
    counts = Counter(map(tuple, replies))
    n = len(replies)
    return (
        1 - 2 * counts[tuple(actual)] / n + sum((v / n) ** 2 for v in counts.values())
    )


def verify(rows, checks):
    for r, c in zip(rows, checks, strict=True):
        if any(r.get(k) != c.get(k) for k in ("group", "game", "at")):
            raise ValueError("replay mismatch")
        if "at" in r:
            use = model.decide("searched", r["fast"][0], r["searched"][0])
            if use != c["changed"] or c["score"] != (r["score"] if use else r["base"]):
                raise ValueError("forecast and full replay disagree")
        elif "score" in c or "changed" in c:
            raise ValueError("unexpected replay")


def details(rows, k):
    outcomes = np.array([[pair[1] - pair[0] for pair in r["sims"][k]] for r in rows])
    target = np.array([r["score"] - r["base"] for r in rows])
    low = np.array([r["depleted"] for r in rows])
    lost = np.array([r["taken"] for r in rows])
    row = np.array([r[k] for r in rows])
    # Expected squared error of a uniformly chosen subset of this sample.
    # Finite-population correction, no independence assumption across arms.
    mean = outcomes.mean(1)
    var = outcomes.var(1)
    mse = np.mean((mean - target) ** 2)

    def error(n):
        return mse + np.mean(var) * (sim.COUNT - n) / (n * (sim.COUNT - 1))

    reply = np.array(
        [sum(w[4] == r["reply"] for w in r["sims"][k]) / sim.COUNT for r in rows]
    )
    print(
        k,
        "MSE 1 3 6 12",
        np.round([error(n) for n in (1, 3, 6, sim.COUNT)], 6),
        "flips",
        int(((outcomes.min(1) < 0) & (outcomes.max(1) > 0)).sum()),
        "reply mass",
        round(float(reply.mean()), 5),
        "covered",
        int((reply > 0).sum()),
        "reply Brier",
        np.mean(
            [reply_error([w[4] for w in r["sims"][k]], r["reply"]) for r in rows]
        ).round(6),
        "brier low,taken",
        np.round(
            [np.mean((row[:, 3] - low) ** 2), np.mean((row[:, 4] - lost) ** 2)], 6
        ),
    )


def report(name, rows, weights):
    base = np.array([r["base"] for r in rows], dtype=float)
    ids = [i for i, r in enumerate(rows) if "at" in r]
    offers = [rows[i] for i in ids]
    print(name, len(rows), prev.record(base), "offers", len(ids))
    if not offers:
        return
    y = np.array([r["score"] - r["base"] for r in offers])
    low = np.array([r["depleted"] for r in offers])
    x = paired(offers)
    print(
        "distinct armies, remaining",
        *[sum(r["sims"][k] for r in offers) for k in ("formations", "remaining")],
        "short losses",
        low.sum(),
        "taken",
        sum(r["taken"] for r in offers),
        "147 brier",
        np.mean([(r["taken"] - r["risk"]) ** 2 for r in offers]).round(6),
    )
    for mode in ("fast", "searched"):
        details(offers, mode)
    short = np.array([r["short"] for r in offers])
    estimates = {"single": None, "distill-fast": None, "distill-search": None}
    for k in estimates:
        estimates[k] = outlast.design([r["x"] for r in offers]) @ weights[k]
    estimates.update(
        zero=y * 0, short=short, calibrated=model.predict(x, weights["calibrated"])
    )
    print(
        "MSE",
        {k: round(float(np.mean((pred - y) ** 2)), 6) for k, pred in estimates.items()},
    )
    selections = {"every": np.ones(len(offers), dtype=bool)}
    for mode in model.MODES:
        selections[mode] = np.array(
            [model.decide(mode, f, s, weights["calibrated"]) for f, s in x]
        )
    selections["exposed"] = np.array([model.exposed(r["searched"]) for r in offers])
    for k, pred in estimates.items():
        if k not in ("zero", "calibrated"):
            selections[k] = pred > outlast.MARGIN
    for mode, z in selections.items():
        after = base.copy()
        after[ids] += z * y
        print(
            mode,
            "changes",
            z.sum(),
            "saved",
            (low & z).sum(),
            prev.record(after),
            summary(after, base, 4),
        )


def run(history, weights, fresh):
    print("layouts", check_layouts())
    splits = load(history, ["train", "history"])
    coeff = fit(splits["train"])
    print("trained", coeff)
    if weights:
        with weights.open("x") as f:
            json.dump(coeff, f)
    if fresh:
        splits.update(load(fresh[:4], ["fresh"]))
        verify(splits["fresh"], read(fresh[4]))
    for name, rows in splits.items():
        report(name, rows, coeff)
    if fresh:
        report("history + fresh", splits["history"] + splits["fresh"], coeff)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("history", type=Path, nargs=4)
    p.add_argument("--weights", type=Path)
    p.add_argument("--fresh", type=Path, nargs=5)
    run(**vars(p.parse_args()))
