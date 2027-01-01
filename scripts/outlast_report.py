"""Score a fixed mobility policy on full four-game blocks, including untouched games."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.models import outlast as model
from scripts import regroup_fresh
from scripts import timing_report as check
from scripts.replan_eval import summary
from scripts.return_eval import SCHEDULE
from scripts.rival_blocks import blocks
from scripts.rival_rows import SPLITS

GROUPS = {
    "train": SPLITS["train"] + SPLITS["dev"],
    "held": SPLITS["held"] + SPLITS["late"] + SPLITS["new"] + SPLITS["fresh"],
    "new": ("149", "149b"),
}


def schedule(groups):
    for g in groups:
        for i, (_, _, b, f) in enumerate(
            regroup_fresh.schedule(check.arena.ev.POOLS, *SCHEDULE[g]), 1
        ):
            yield g, i, b, f


def check_layouts():
    sets = []
    for name, groups in GROUPS.items():
        armies = {x for _, _, b, _ in schedule(groups) for x in check.layout(b)}
        if len(armies) != 3 * sum(SCHEDULE[g][1] for g in groups):
            raise ValueError("repeated opening")
        print(name, "armies", len(armies))
        sets.append(armies)
    check.separate(*sets)


def load(source, features, parts):
    groups = [g for name in parts for g in GROUPS[name]]
    result = {name: [] for name in parts}
    with source.open() as a, features.open() as b:
        for (g, i, army, first), game, row in zip(
            schedule(groups), map(json.loads, a), map(json.loads, b), strict=True
        ):
            if (game["group"], game["game"], game["board"], game["first"]) != (
                g,
                i,
                army,
                first,
            ) or (row["group"], row["game"], row["base"]) != (g, i, game["score"]):
                raise ValueError("wrong game in split")
            name = next(n for n in parts if g in GROUPS[n])
            result[name].append(row)
    for rows in result.values():
        blocks([(r["group"], r["game"]) for r in rows])
    return result


def learn(train):
    if any(r["group"] not in GROUPS["train"] for r in train):
        raise ValueError("unexpected training example")
    offers = [r for r in train if "x" in r]
    return model.fit([r["x"] for r in offers], [r["score"] - r["base"] for r in offers])


def record(scores):
    return [(scores == y).sum().item() for y in (1, 0.5, 0)]


def report(name, rows, weights):
    base = np.array([r["base"] for r in rows])
    ids = [i for i, r in enumerate(rows) if "x" in r]
    offers = [rows[i] for i in ids]
    print(name, len(rows), "base", record(base), "offers", len(ids))
    print("pending", sum(r.get("pending", False) for r in rows))
    if not offers:
        return
    x = np.asarray([r["x"] for r in offers])
    y = np.array([r["score"] - r["base"] for r in offers])
    taken = np.array([r["taken"] for r in offers])
    depleted = np.array([r["depleted"] for r in offers])
    print(
        "views",
        sum(r["views"] for r in offers),
        "responses",
        np.sum([r["replies"] for r in offers], axis=0),
    )
    print(
        "instant loss",
        taken.sum(),
        "forecast",
        x[:, 0].sum().round(3),
        "within two",
        depleted.sum(),
    )
    for k, predicted in (
        ("zero", np.zeros_like(y)),
        ("rollout", x[:, 1]),
        ("learned", model.design(x) @ weights),
    ):
        print(k, "MSE", round(float(((predicted - y) ** 2).mean()), 6))
    results = {}
    for mode in model.MODES:
        select = np.array([model.decide(mode, z, weights) for z in x])
        after = base.copy()
        after[ids] += y * select
        results[mode] = after
        print(
            mode,
            "changes",
            select.sum(),
            "saved",
            (select & depleted).sum(),
            record(after),
            summary(after, base, 4),
        )
    print("learned minus always", summary(results["learned"], results["always"], 4))


def run(source, features, weights, fresh):
    check_layouts()
    splits = load(source, features, ["train", "held"])
    coeff = learn(splits["train"])
    if weights:
        with weights.open("x") as f:
            json.dump(coeff.tolist(), f)
    if fresh:
        splits.update(load(*fresh, ["new"]))
    for name, rows in splits.items():
        report(name, rows, coeff)
    if fresh:
        for g in GROUPS["new"]:
            report(g, [r for r in splits["new"] if r["group"] == g], coeff)
        report("held + new", splits["held"] + splits["new"], coeff)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--fresh", type=Path, nargs=2)
    run(**vars(p.parse_args()))
