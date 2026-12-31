"""Audit recomputed masked decisions before scoring enemy ranks or outcomes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from scripts import intent_eval as ev
from scripts import intent_plain as plain
from scripts import rail_check
from scripts.rail_report import comparable, ending

pe = ev.pe
intent = ev.intent
verify = ev.report.verify
MODES = ("base", *intent.MODES)


def serialized(c):
    return json.loads(json.dumps(ev.describe(c)))


def realized(c, army):
    at = pe.cover.Evidence(c.root.history).at
    return [int(army[at[d.source]] == -1) for d in c.readings]


def chosen(c, mode):
    cells = {d.source for d in c.readings if d.accepts(mode)}
    if not cells:
        raise ValueError("no accepted evidence")
    return replace(
        c,
        signals=tuple(s for s in c.signals if s.source in cells),
        readings=tuple(d for d in c.readings if d.source in cells),
    )


def check_trigger(r, version, mode, offers, branch):
    t = ev.first(offers, mode)
    if branch and (branch["at"] not in offers or not offers[branch["at"]].accept(mode)):
        raise ValueError("unapproved alarm")
    if t != (branch or {}).get("at"):
        # Pending plans may veto an offer. Reproduce those decisions.
        _, c, _, h, score = pe.play(version, r, mode, offers, strategy=intent)
        if (
            (len(c.root.history) if c else None) != (branch or {}).get("at")
            or h != verify.path(r, branch)
            or score != (branch["score"] if branch else r["score"])
        ):
            raise ValueError("wrong first decision")


@torch.no_grad()
def audit(job):
    (_g, _i, version, r), row = job
    actor = pe.controller(version).actor
    own = ev.private_setup(r["board"], 0)
    h = r["events"]
    offers = pe.screen(actor, own, r["first"], h, strategy=intent)
    if row["offers"] != [serialized(c) for c in offers.values()] or set(
        row["trials"]
    ) - set(intent.MODES):
        raise ValueError("different predictions")
    if verify.score(r, h) != r["score"]:
        raise ValueError("incorrect original score")
    results = {"base": (r["score"], ending(actor, r, h))}
    cache = {}
    sample = None
    for mode in intent.MODES:
        branch = row["trials"].get(mode)
        check_trigger(r, version, mode, offers, branch)
        if not branch:
            results[mode] = results["base"]
            continue
        t = branch["at"]
        c = offers[t]
        selected = chosen(c, mode)
        if t not in cache:
            line = verify.path(r, branch)
            after = verify.score(r, line)
            if (
                line[:t] != h[:t]
                or tuple(line[t][1:3]) != c.move
                or after != branch["score"]
                or (after == 0 and len(line) <= t + 4)
            ):
                raise ValueError("invalid intervention")
            verify.verify_response(actor, own, r, c, branch)
            cache[t] = (branch, ending(actor, r, line))
        original, counts = cache[t]
        if comparable(original) != comparable(branch):
            raise ValueError("shared branch mismatch")
        tags = counts.copy()
        tags.update(rail_check.verify(selected, r["board"]))
        tags["changed"] = 1
        if mode == "wide":
            sample = (c.readings, realized(c, r["board"]))
        results[mode] = (branch["score"], tags)
    return results, sample


def quick(item):
    (i, r), row = item
    if row["game"] != i:
        raise ValueError("mispaired control")
    state = r["initial"]
    control = row["original"]
    if control != pe.arena.result(state, r["first"], r["events"]):
        raise ValueError("wrong result")
    if not row.get("offer"):
        return dict.fromkeys(MODES, (control, Counter())), None
    decision = row["offer"]
    t = decision["at"]
    v = plain.reconstruct(ev.private_setup(state, 0), 0, r["first"], r["events"][:t])
    if decision["old"] != r["events"][t][1:3]:
        raise ValueError("different original move")
    readings = [intent.Reading(**a) for a in decision["readings"]]
    at = pe.cover.Evidence(v.history).at
    y = [int(state[at[d.source]] == -1) for d in readings]
    if row["labels"] != y:
        raise ValueError("wrong rank label")
    for key, action in (("base", "old"), ("defence", "new")):
        d = row[key]
        h = r["events"][:t] + d["suffix"]
        if (
            d["at"] != t
            or h[t][1:3] != decision[action]
            or verify.score({"board": state, "first": r["first"]}, h) != d["score"]
        ):
            raise ValueError("wrong quick branch")
    a, b = row["base"]["score"], row["defence"]["score"]
    result = {"base": (a, Counter(different=int(a != control)))}
    for mode in intent.MODES:
        eligible = [z for x, z in zip(readings, y, strict=True) if x.accepts(mode)]
        result[mode] = (
            (b, Counter(real=max(eligible), changed=1)) if eligible else (a, Counter())
        )
    return result, (readings, y)


def scores(rows, width):
    base = [x["base"][0] for x in rows]
    table = {}
    metrics = (
        ("changed", "real", "different")
        if width == 2
        else ("changed", "real", "rail_loss", "short_games")
    )
    for m in MODES:
        values, counts = zip(*(x[m] for x in rows), strict=True)
        total = Counter()
        for c in counts:
            total.update(c)
        table[m] = {
            **pe.arena.replan_eval.summary(values, base, width),
            "wdl": [values.count(k) for k in (1, 0.5, 0)],
            "audit": {k: total[k] for k in metrics},
        }
    return table


def calibration(samples, width):
    # Pick one cell per first actionable alarm, without looking at its identity.
    pairs = []
    for i, sample in enumerate(samples):
        if not sample:
            continue
        readings, y = sample
        j = max(range(len(readings)), key=lambda k: readings[k].prior)
        pairs.append((i // width, readings[j], y[j]))
    if not pairs:
        return {"n": 0}
    groups, readings, labels = zip(*pairs, strict=True)
    _, index = np.unique(groups, return_inverse=True)
    n = np.bincount(index)
    rng = np.random.default_rng(135)
    draw = rng.integers(len(n), size=(10000, len(n)))
    table = {"n": len(labels), "groups": len(n), "hits": sum(labels)}
    target = np.array(labels)
    raw = np.array([x.prior for x in readings])
    for name in ("prior", "search", "policy"):
        pred = (
            raw if name == "prior" else np.array([x.estimate(name) for x in readings])
        )
        err = (target - pred) ** 2
        delta = err - (target - raw) ** 2
        totals = np.bincount(index, weights=delta)
        sample = totals[draw].sum(1) / n[draw].sum(1)
        table[name] = {
            "expected": round(float(pred.sum()), 4),
            "brier": round(float(err.mean()), 6),
            "difference": round(float(delta.mean()), 6),
            "ci": np.quantile(sample, [0.025, 0.975]).round(6).tolist(),
        }
    return table


def run(runs, source, output, workers, fast, validation):
    if validation and not fast:
        raise ValueError("validation requires --fast")
    if fast:
        if runs:
            raise ValueError("use --fast without --run")
        games = (
            islice(plain.jobs(fast, 1536), 2048, None)
            if validation
            else plain.jobs(fast, 1024)
        )
        with source.open() as f:
            results = list(map(quick, zip(games, map(json.loads, f), strict=True)))
        width = 2
    else:
        if not runs:
            raise ValueError("missing controls")
        pe.arena.search.setup()
        jobs = list(ev.report.games(runs, source))
        with ProcessPoolExecutor(workers, initializer=pe.arena.search.setup) as pool:
            results = list(pool.map(audit, jobs))
        width = 4
    a, b = zip(*results, strict=True)
    data = {"scores": scores(a, width), "calibration": calibration(b, width)}
    with output.open("x") as f:
        json.dump(data, f, indent=2)
    print(data["calibration"])
    for m, x in data["scores"].items():
        print(m, x["wdl"], x["diff"], x["audit"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2)
    p.add_argument("--fast", type=Path)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
