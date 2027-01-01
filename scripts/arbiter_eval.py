"""Replay each distinct set of accepted opportunities from the opening, in both seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts import arbiter_screen as scan
from scripts.replan_eval import summary

policy = scan.policy
ev = scan.ev
ARMS = {name: (name, 6) for name in policy.MODES}
ARMS["extended"] = ("consensus", 10)


def offers(r):
    pairs = {}
    for item in r["rows"]:
        if x := item["offer"]:
            q = policy.Offer(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in x.items()}
            )
            pairs[item["at"]] = q
    return pairs


def groups(pairs):
    choices = {}
    for name, settings in ARMS.items():
        accepted = tuple(t for t, q in pairs.items() if q.use(*settings))
        if accepted:
            choices.setdefault(accepted, []).append(name)
    return choices


def rows(paths, screen, fresh):
    with screen.open() as src:
        for g, r in zip(scan.source(paths, fresh), map(json.loads, src), strict=True):
            if (g["group"], g["game"], g["score"]) != (
                r["group"],
                r["game"],
                r["base"],
            ):
                raise ValueError("different control or schedule")
            # Check every eligible turn is present, not just accepted attacks.
            own = scan.private_setup(g["board"], 0)
            expected = [
                (t, m)
                for t, v, m in scan.positions(own, g["first"], g["events"])
                if policy.opportunity(v, m)
            ]
            if [t for t, _ in expected] != [x["at"] for x in r["rows"]]:
                raise ValueError("missed opportunity")
            yield g, r


def replay(g, pairs, accepted, names):
    agent = policy.Player(
        ev.web.player,
        scan.player.weights,
        mode=ARMS[names[0]][0],
        limit=ARMS[names[0]][1],
    )
    h, y = scan.games.controls.play(agent, g["board"], g["first"])
    old = g["events"]
    if h == old:
        return None
    t = next(i for i, (a, b) in enumerate(zip(old, h)) if a != b)
    if (
        t not in accepted
        or old[t][0] != 0
        or h[t][0] != 0
        or tuple(old[t][1:3]) != pairs[t].hit
        or tuple(h[t][1:3]) != pairs[t].wait
    ):
        raise ValueError("unexpected fork")
    return {"at": t, "names": names, "contact": old[t][3], "score": y, "suffix": h[t:]}


@torch.no_grad()
def evaluate(item):
    g, r = item
    pairs = offers(r)
    forks = []
    for accepted, names in groups(pairs).items():
        change = replay(g, pairs, accepted, names)
        if change:
            forks.append(change)
    return {
        "group": g["group"],
        "game": g["game"],
        "base": g["score"],
        "changes": forks,
    }


def report(records):
    base = [r["base"] for r in records]
    print("baseline", len(base), [base.count(y) for y in (1, 0.5, 0)])
    for name in ARMS:
        labels = [
            next((x["score"] for x in r["changes"] if name in x["names"]), r["base"])
            for r in records
        ]
        n = sum(name in x["names"] for r in records for x in r["changes"])
        print(name, n, [labels.count(y) for y in (1, 0.5, 0)], summary(labels, base, 4))


def run(weights, screen, output, paths, workers, fresh):
    print("layouts", scan.games.layouts(), flush=True)
    records = []
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=scan.setup, initargs=(weights,)
        ) as pool,
    ):
        for r in pool.map(evaluate, rows(paths, screen, fresh)):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            records.append(r)
            if r["changes"]:
                print(
                    r["group"],
                    r["game"],
                    r["base"],
                    [(x["names"], x["score"]) for x in r["changes"]],
                    flush=True,
                )
    report(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("weights", "screen", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--fresh", action="store_true")
    subset.add_argument("--extra", action="store_const", dest="fresh", const="extra")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
