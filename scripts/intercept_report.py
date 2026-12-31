"""Recompute decisions from private observations before scoring complete games."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from scripts import intercept_check as audit
from scripts import intercept_eval as ev
from scripts.replan_eval import summary

policy = ev.policy
modes = ("base", "full", "stage", "rolling", "guarded", "prefer", "escape")


def records(runs, source):
    with source.open() as f:
        for (g, i, version, r), row in zip(
            ev.jobs(runs), map(json.loads, f), strict=True
        ):
            if version != "119" or (g, i, r["score"]) != (
                row["group"],
                row["game"],
                row["base"],
            ):
                raise ValueError("mismatched game")
            if any((m in row) != ("start" in row) for m in modes[1:]):
                raise ValueError("incomplete result")
            yield r, row


def line(r, item):
    if not item or not item["actions"]:
        if item and ("suffix" in item or item["score"] != r["score"]):
            raise ValueError("unexpected change")
        return r["events"]
    t = item["actions"][0]["at"]
    h = r["events"][:t] + item["suffix"]
    if (
        h[:t] != r["events"][:t]
        or item["actions"][0]["old"] != r["events"][t][1:3]
        or ev.arena.result(r["board"], r["first"], h) != item["score"]
    ):
        raise ValueError("invalid trajectory")
    return h


def observe(own, first, h):
    v = reconstruct(own, 0, first, h)
    if v != reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, h))):
        raise ValueError("changed view")
    return v


def missed(actor, own, first, h):
    """Actual quiet staging -> gate -> flag after a preventable quiet move."""
    if len(h) < 6 or h[-1][0] != 1 or h[-1][3] != 4 or h[-6][3]:
        return False
    a, b, c = h[-5], h[-3], h[-1]
    if a[3] or a[2] != b[1] or b[2] != c[1] or c[1] != c[2] - 5:
        return False
    v = observe(own, first, h[:-6])
    p = policy.propose(actor, v, tuple(h[-6][1:3]))
    return bool(p and tuple(a[1:3]) in p.raids)


def verify(actor, r, item, mode, cache):
    own = private_setup(r["board"], 0)
    h = line(r, item)
    y = item["score"] if item else r["score"]
    stats = Counter(games=1, changed=int(h != r["events"]))
    stats[
        "win"
        if y == 1
        else "draw"
        if y
        else "flag_loss"
        if h[-1][3] == 4
        else "blocked"
    ] += 1
    stats["missed"] += missed(actor, own, r["first"], h)
    if not item:
        return y, stats
    due = 0
    last = -1
    for node in item["actions"]:
        t = node["at"]
        old = tuple(node["old"])
        move = tuple(node["move"])
        if t <= last or (due and t != last + 2) or h[t][:3] != [0, *move]:
            raise ValueError("misaligned action")
        v = observe(own, r["first"], h[:t])
        if "raids" in node:
            if due and mode != "rolling":
                raise ValueError("plan interrupted")
            p = policy.propose(
                actor,
                v,
                old,
                full_only=mode == "full",
                guarded=mode == "guarded",
                prefer_safe=mode in ("prefer", "escape"),
            )
            if not p or node != json.loads(json.dumps(ev.describe(p))):
                raise ValueError("different proposal")
            stats["hang"] += int(p.move in policy.Defence(v).guard.hangs)
            if p not in cache:
                cache[p] = audit.verify(p)
            stats.update(cache[p])
            stats["full" if p.full else "conditional"] += 1
            stats["renewal"] += bool(due)
            due = p.remaining(h[t + 1]) if t + 1 < len(h) else 0
            stats["signal"] += int(not p.full and due == 2)
        elif node.get("escape"):
            if (
                mode != "escape"
                or due
                or last < 0
                or policy.escape(v, old) != move
                or not audit.ck.safe(audit.ck.position(v), move)
            ):
                raise ValueError("invalid escape")
            stats["escape"] += 1
        else:
            if (
                not due
                or due != node["depth"]
                or policy.finish(actor, v, old, due) != move
            ):
                raise ValueError("broken commitment")
            stats["redirect"] += int(move != old)
            due -= 1
        if y == 0 and len(h) <= t + 2 * (due + 1):
            raise ValueError("defeat inside guarantee")
        last = t
    if due and last + 2 < len(h):
        raise ValueError("missing follow-up")
    return y, stats


@torch.no_grad()
def check(pair):
    r, row = pair
    actor = ev.pe.controller("119").actor
    cache = {}
    results = {}
    for m in modes:
        item = None if m == "base" else row.get(m)
        results[m] = verify(actor, r, item, m, cache)
    return row["group"], row["game"], results


def run(runs, source, workers):
    ev.arena.search.setup()
    totals = {m: Counter() for m in modes}
    scores = {m: [] for m in modes}
    with ProcessPoolExecutor(workers, initializer=ev.arena.search.setup) as pool:
        for g, i, out in pool.map(check, records(runs, source)):
            for m, (y, counts) in out.items():
                totals[m].update(counts)
                scores[m].append(y)
            if out["stage"][1]["changed"]:
                print(g, i, [a[0] for a in out.values()], flush=True)
    for m in modes:
        print(m, dict(totals[m]), summary(scores[m], scores["base"], 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2, required=True)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
