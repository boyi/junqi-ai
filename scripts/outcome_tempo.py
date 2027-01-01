"""Test the clear-route veto separately from estimates learned on prior games."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import outlast
from junqi.search import quiet_tempo as tempo
from scripts import outcome_report as report

games = report.games


def distances(g, r):
    b, f = g["board"], g["first"]
    h = g["events"][: r["at"]]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    other = reconstruct(own[::-1], 1, 1 - f, list(map(reverse, h)))
    if v != other:
        raise ValueError("different seat")
    a = r["offer"]
    q = outlast.Rescue(tuple(a["old"]), tuple(a["move"]), a["choices"], a["extra"])
    return [tempo.routes(v, q, speculative=s) for s in (False, True)]


def veto(item):
    g, r = item
    calls = []

    def refuse(*args):
        raise ValueError("unnecessary forecast")

    def decide(actor, v, q):
        calls.append((len(v.history), q.old, q.move))
        return tempo.Preserve(refuse)(actor, v, q)

    if games.play(g["board"], g["first"], decide) != (g["events"], g["score"]):
        raise ValueError("veto should retain original")
    if calls != [(r["at"], tuple(r["offer"]["old"]), tuple(r["offer"]["move"]))] * 2:
        raise ValueError("proposal changed")
    return report.group(g)


def show(part, source, rows, workers, contact=None):
    inputs = (g for g in report.read(source) if g["group"] in games.GROUPS[part])
    jobs = []
    masks = [[], []]
    for g, r in zip(inputs, rows, strict=True):
        if report.group(g) != report.group(r):
            raise ValueError("wrong game")
        if "at" not in r:
            for m in masks:
                m.append(False)
            continue
        for i, (old, new) in enumerate(distances(g, r)):
            masks[i].append(old < new)
        if masks[0][-1]:
            jobs.append((g, r))
    if workers and jobs:
        with ProcessPoolExecutor(workers, initializer=games.ev.web.setup) as pool:
            print("replayed vetoes", list(pool.map(veto, jobs)), flush=True)
    base = np.array([r["base"] for r in rows])
    contact_policy(rows, masks[0], contact)
    for mode, mask in zip(("clear", "speculative"), masks, strict=True):
        for k in ("3-two", "4-four"):

            def use(r, key=k):
                return (
                    "at" in r
                    and report.search.gain(r["pred"][key]) > report.search.value.MARGIN
                )

            decisions = [
                not vetoed and use(r) for r, vetoed in zip(rows, mask, strict=True)
            ]
            after = np.array(
                [
                    r["score"] if accept else r["base"]
                    for r, accept in zip(rows, decisions, strict=True)
                ]
            )
            print(
                part,
                k,
                mode,
                sum(mask),
                "used",
                sum(decisions),
                report.summary(after, base, 4),
                flush=True,
            )


def contact_policy(rows, mask, path):
    before = []
    after = []
    count = long = 0
    checks = report.read(path) if path else [None] * len(rows)
    for r, skip, c in zip(rows, mask, checks, strict=True):
        before.append(r["base"])
        use = False
        if not skip and "at" in r:
            urgent = r["hits"] * 2 >= report.search.paired.COUNT
            long += int(urgent)
            pair = r["pred"]["150" if urgent else "3-two"]
            use = report.search.gain(pair) > report.search.value.MARGIN
        count += int(use)
        after.append(r["score"] if use else r["base"])
        if path:
            expected = {"group": r["group"], "game": r["game"]}
            if "at" in r:
                expected.update(at=r["at"], changed=use, score=after[-1])
            if c != expected:
                raise ValueError("wrong contact replay")
    print(
        "contact long, used", long, count, report.summary(after, before, 4), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("history", "fresh"))
    p.add_argument("inputs", nargs=4, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--contact", type=Path)
    a = p.parse_args()
    show(a.part, a.inputs[0], report.load(a.part, *a.inputs), a.workers, a.contact)
