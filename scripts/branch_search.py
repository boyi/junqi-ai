"""Play every requested divergence from the opening with both physical seats."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.models.branch_value import MODES, load
from junqi.search import branch_play as play
from scripts import branch_pairs as pairs
from scripts.officer_search import inputs

ev = pairs.ev
RULES = (*MODES, "robust")


def setup(folder):
    global models
    ev.web.setup()
    models = load(folder)


def execute(r, mode):
    b, first = r["board"], r["first"]
    player = play.Player(ev.web.player, models, mode)
    line, score = ev.arena.play(player, b, first, 0)
    if ev.arena.play(player, b, first, 1) != (line, score):
        raise ValueError("movement changed across seats")
    if ev.arena.result(b, first, line) != score:
        raise ValueError("invalid result")
    return line, score


@torch.no_grad()
def compare(job):
    g, i, r, arc = job
    h, y = ev.baseline(r, arc)
    row = {"group": g, "game": i, "base": y}
    own = private_setup(r["board"], 0)
    hit = next(pairs.scan(ev.web.player.actor, own, r["first"], h), None)
    if not hit:
        return row
    t, v, pair = hit
    old = tuple(h[t][1:3])
    q = play.assess(ev.web.player, models, v, old, pair)
    row.update(at=t, direct=old == pair.attack, decision=asdict(q))
    if not q.depth:
        row["veto"] = "margin" if max(q.gains.values()) <= play.MARGIN else "safety"
        return row
    # At most one intervention. All accepting modes play the same action
    # followed by the unchanged base. A pending promise retires all modes.
    rules = [name for name in RULES if q.use(name)]
    line, score = execute(r, rules[0])
    if line == h:
        if score != y:
            raise ValueError("inconsistent control score")
        row["veto"] = "pending"
        return row
    if line[:t] != h[:t] or tuple(line[t][1:3]) != pair.other(old):
        raise ValueError("unexpected divergence")
    row.update(rules=rules, score=score, control=h[t:], suffix=line[t:])
    return row


def report(rows):
    base = [r["base"] for r in rows]
    print(
        len(rows),
        Counter(base),
        Counter(r.get("veto", "played" if "rules" in r else "no pair") for r in rows),
    )
    for name in RULES:
        y = [r["score"] if name in r.get("rules", ()) else r["base"] for r in rows]
        n = sum(name in r.get("rules", ()) for r in rows)
        print(name, n, Counter(y), ev.web.stats.report.summary(y, base, 4))


def run(folder, output, archive, runs, workers):
    results = []
    with (
        ProcessPoolExecutor(workers, initializer=setup, initargs=(folder,)) as pool,
        output.open("x") as f,
    ):
        for r in pool.map(compare, ev.data.jobs(archive, runs)):
            results.append(r)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            if "rules" in r:
                print(
                    r["group"],
                    r["game"],
                    r["at"] + 1,
                    r["rules"],
                    r["base"],
                    r["score"],
                    flush=True,
                )
    report(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    inputs(p)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
