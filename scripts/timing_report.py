"""Verify public decisions and terminal scores separately before comparing policies."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import rail_decision as rd
from scripts import timing_search as search

data = search.data
timing = search.timing
arena = search.arena
KEYS = ("00", "10", "01", "11")


def layout(board):
    return {arena.ev.identity(h) for h in arena.ev.games.halves(board)}


def feed(source):
    with source.open() as f:
        yield from map(json.loads, f)


def quick(positions, source, seed, count):
    for (i, r), row in zip(
        data.plain.jobs(positions, count, seed), feed(source), strict=True
    ):
        if row["game"] != i:
            raise ValueError("different fast game")
        yield (None, i, "119", {**r, "board": r["initial"]}), row


def strong(runs, source, known=False):
    for j, row in zip(search.jobs(runs, known), feed(source), strict=True):
        if (row["group"], row["game"]) != j[:2]:
            raise ValueError("different searched game")
        yield j, row


def rail_loss(own, first, h):
    # Same event definition as rail_report. No dependence on whether we acted.
    if len(h) < 4 or h[-1][0] != 1 or h[-1][3] != 4:
        return 0
    a, b = h[-3], h[-1]
    if a[1] >= 30 or not a[2] == b[1] == b[2] - 5:
        return 0
    v = reconstruct(own, 0, first, h[:-4])
    d = timing.rail.Defence(v)
    if d.check([tuple(h[-4][1:3])], 2, True):
        raise ValueError("lost within promised defence")
    return int(bool(d.check(v.actions, 2, True)))


def verify_node(actor, own, first, h, node):
    t = node["at"]
    if not 0 <= t < len(h) or h[t][0] or h[t][1:3] != node["old"]:
        raise ValueError("misaligned decision")
    v = reconstruct(own, 0, first, h[:t])
    back = reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, h[:t])))
    if v != back:
        raise ValueError("different private views")
    c = timing.propose(actor, v, tuple(h[t][1:3]))
    if not c or json.loads(json.dumps(data.describe(actor, c))) != node:
        raise ValueError("proposal or features changed")
    return c


@torch.no_grad()
def verify(item):
    (_group, _i, version, r), row = item
    b, first, h = r["board"], r["first"], r["events"]
    own = private_setup(b, 0)
    if row["base"] != arena.result(b, first, h):
        raise ValueError("wrong baseline")
    nodes = row["nodes"]
    if (
        (nodes and "" not in nodes)
        or not nodes.keys() <= {"", "1", "0"}
        or set(row["lines"]) != {k + "1" for k in nodes}
    ):
        raise ValueError("invalid decision tree")
    if nodes:
        actor = search.pe.controller(version).actor
        for k, node in nodes.items():
            parent = data.path(h, row, k + "0") if k else h
            c = verify_node(actor, own, first, parent, node)
            t = node["at"]
            if k and t < nodes[""]["at"] + 2:
                raise ValueError("decisions out of order")
            d = row["lines"][k + "1"]
            if d["at"] != t or not d["suffix"] or tuple(d["suffix"][0][1:3]) != c.move:
                raise ValueError("wrong defence")
            line = parent[:t] + d["suffix"]
            if d["score"] != arena.result(b, first, line) or (
                not d["score"] and len(line) <= t + 4
            ):
                raise ValueError("wrong result or broken defence")
    return {k: rail_loss(own, first, data.path(h, row, k)) for k in KEYS}


def example(row, width):
    return rd.Example(
        row["game"] // width, row["nodes"], {k: data.outcome(row, k) for k in KEYS}
    )


def checked(items, workers):
    rows = list(items)
    with ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool:
        audited = list(pool.map(verify, rows, chunksize=4))
    return (
        [r for _, r in rows],
        audited,
        set().union(*(layout(j[-1]["board"]) for j, _ in rows)),
    )


def separate(*groups):
    if any(a & b for a, b in combinations(groups, 2)):
        raise ValueError("overlapping or reflected openings")


def summary(rows, audited, model, width):
    base = [r["base"] for r in rows]
    table = {}
    for mode in rd.MODES:
        keys = [model.decide(mode, r["nodes"]) for r in rows]
        scores = [data.outcome(r, k) for r, k in zip(rows, keys, strict=True)]
        table[mode] = {
            **arena.replan_eval.summary(scores, base, width),
            "wdl": [scores.count(x) for x in (1, 0.5, 0)],
            "rail": sum(a[k] for a, k in zip(audited, keys, strict=True)),
            "choices": dict(Counter(keys)),
            "vs_first": arena.replan_eval.summary(
                scores, [data.outcome(r, "10") for r in rows], width
            ),
        }
    active = sum(bool(r["nodes"]) for r in rows)
    return {
        "games": len(rows),
        "active": active,
        "after_wait": sum("0" in r["nodes"] for r in rows),
        "after_save": sum("1" in r["nodes"] for r in rows),
        "scores": table,
    }


def show(label, result):
    print(label, *(result[k] for k in ("games", "active", "after_wait", "after_save")))
    for m, s in result["scores"].items():
        print(m, s["wdl"], s["diff"], s["ci"], s["rail"], s["choices"], flush=True)


def run(output, train, fast, held, fit, workers):
    arena.search.setup()
    if bool(train) == bool(fit) or bool(fit) != bool(held) or (fast and not train):
        raise ValueError("provide training inputs or a frozen fit and searched data")
    if train:
        rows, audited, seen = checked(quick(*train, 4500122, 2048), workers)
        xs = [example(r, 2) for r in rows]
        model = rd.learn(xs)
        result = {"model": model.dump(), "train": summary(rows, audited, model, 2)}
        show("train", result["train"])
        if fast:
            rows, audited, other = checked(quick(*fast, 4500136, 1024), workers)
            separate(seen, other)
            result["fast"] = summary(rows, audited, model, 2)
            show("fast", result["fast"])
    else:
        model = rd.Policy.load(json.loads(fit.read_text())["model"])
        rows, audited, seen = checked(strong([("136", held[0])], held[1]), workers)
        # Regenerate both schedules, including all mirror equivalences.
        groups = [
            set().union(
                *(
                    layout(b)
                    for block in data.plain.gate_positions.pairs(seed, n)
                    for b in block
                )
            )
            for seed, n in ((4500122, 2048), (4500136, 1024))
        ]
        separate(seen, *groups)
        result = {"new": summary(rows, audited, model, 4)}
        show("new", result["new"])
    with output.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    for arg in ("train", "fast", "held"):
        p.add_argument("--" + arg, type=Path, nargs=2)
    p.add_argument("--fit", type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
