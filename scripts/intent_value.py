"""Fit on paired fast continuations, freeze, then score disjoint opening groups."""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import rail_gain as gain
from scripts import intent_report as report

ev = report.ev
arena = ev.arena


@dataclass(frozen=True)
class Case:
    name: str
    base: float
    save: float
    x: list
    extra: list

    def features(self, behavior):
        return self.x + self.extra if behavior else self.x


def remember(board, seen):
    seen.update(arena.ev.identity(half) for half in arena.ev.games.halves(board))


def inputs(actor, own, first, h, offer, check_live=False):
    t = offer["at"]
    old = tuple(h[t][1:3])
    v = reconstruct(own, 0, first, h[:t])
    back = reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, h[:t])))
    if v != back:
        raise ValueError("different private observations")
    c = gain.rail.propose(actor, v, old)
    if not c or ev.rail_eval.describe(c) != {
        k: field for k, field in offer.items() if k != "readings"
    }:
        raise ValueError("different proposal")
    readings = [ev.intent.Reading(**d) for d in offer["readings"]]
    if [d.source for d in readings] != [s.source for s in c.signals]:
        raise ValueError("wrong cells")
    if check_live and report.serialized(ev.intent.propose(actor, back, old)) != offer:
        raise ValueError("could not reproduce evidence")
    return gain.local(actor, c), gain.evidence(readings)


def quick(source, path, seen, skip, count):
    actor = ev.pe.controller("119").actor
    jobs = islice(report.plain.jobs(source, skip + count), 2 * skip, None)
    with path.open() as f:
        for job, d in zip(jobs, map(json.loads, f), strict=True):
            i, r = job
            board = r["initial"]
            remember(board, seen)
            measured, _ = report.quick((job, d))
            base = measured["base"][0]
            if "offer" not in d:
                yield Case(str(i), base, base, [], [])
                continue
            x, extra = inputs(
                actor, private_setup(board, 0), r["first"], r["events"], d["offer"]
            )
            yield Case(str(i), base, measured["wide"][0], x, extra)


def searched(runs, path, seen):
    for (g, i, version, r), d in ev.report.games(runs, path):
        remember(r["board"], seen)
        name = f"{g}/{i}"
        base = r["score"]
        if "wide" not in d["trials"]:
            yield g, Case(name, base, base, [], [])
            continue
        branch = d["trials"]["wide"]
        t = branch["at"]
        offer = next(o for o in d["offers"] if o["at"] == t)
        actor = ev.pe.controller(version).actor
        x, extra = inputs(
            actor,
            private_setup(r["board"], 0),
            r["first"],
            r["events"],
            offer,
            g == "135",
        )
        score = report.verify.score(r, report.verify.path(r, branch))
        if score != branch["score"] or offer["new"] != branch["suffix"][0][1:3]:
            raise ValueError("wrong action or result")
        yield g, Case(name, base, score, x, extra)


def fit(train):
    examples = [x for x in train if x.x]
    return {
        name: gain.fit(
            [x.features(use) for x in examples],
            [x.save - x.base for x in examples],
            use,
        )
        for name, use in (("local", False), ("behavior", True))
    }


def summary(cases, models, width):
    base = [c.base for c in cases]
    table = {}
    for name, model in {"wide": None, **models}.items():
        values = []
        changed = {}
        for c in cases:
            accept = False
            if c.x:
                delta = model.delta(c.features(model.behavior)) if model else 1.0
                changed[c.name] = round(delta, 8)
                accept = delta > 0
            values.append(c.save if accept else c.base)
        table[name] = {
            **arena.replan_eval.summary(values, base, width),
            "wdl": [values.count(k) for k in (1, 0.5, 0)],
            "accepted": sum(q > 0 for q in changed.values()),
            "predictions": changed,
        }
    return table


@torch.no_grad()
def run(runs, source, train, test, branches, output):
    arena.search.setup()
    used, valid, other = set(), set(), set()
    training = list(quick(source, train, used, 0, 1024))
    models = fit(training)
    testing = list(quick(source, test, valid, 1024, 512))
    past, new = [], []
    for g, c in searched(runs, branches, other):
        (new if g == "135" else past).append(c)
    if used & valid or used & other or valid & other:
        raise ValueError("repeated or reflected half across splits")
    if not new or not past:
        raise ValueError("expected both comparison batches")
    result = {"models": {k: asdict(v) for k, v in models.items()}}
    print("training alarms", sum(bool(x.x) for x in training))
    for label, cases, width in (
        ("fast", testing, 2),
        ("history", past, 4),
        ("new", new, 4),
    ):
        table = summary(cases, models, width)
        result[label] = table
        for name, r in table.items():
            print(label, name, r["accepted"], r["wdl"], r["diff"], r["ci"])
    with output.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    ev.pe.ev.inputs(p)
    for name in ("source", "train", "test", "branches", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
