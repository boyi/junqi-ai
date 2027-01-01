"""Matched 164 vs 163 on a shared series of 140 controls."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, attack_cost, exit_cost, pursuit_trap, response_cost
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import reexposure_strict as strict
from scripts.replan_eval import summary

KEYS = ("group", "game", "side", "first")


def source(paths):
    seen = set()
    if len(paths) not in (2, 4):
        raise ValueError("need pairs of 140 and 163 records")
    for reference, combined in zip(paths[::2], paths[1::2], strict=True):
        with combined.open() as src:
            for (g, _), row in zip(
                match.source([reference]), map(json.loads, src), strict=True
            ):
                key = tuple(g[k] for k in KEYS)
                if key in seen or any(g[k] != row[k] for k in KEYS):
                    raise ValueError("wrong or duplicate pair")
                seen.add(key)
                yield g, row


def line(g, row):
    """Reattach the suffix to the 140 trajectory and referee the score."""
    edits = row.get("edits", [])
    if not edits:
        expected = set(KEYS)
        if row.get("blocked") is True:
            expected.add("blocked")
        if set(row) != expected:
            raise ValueError("incomplete trajectory")
        return g["events"], g["score"]
    times = [item[0] for item in edits]
    t = times[0]
    h = g["events"]
    if (
        times != sorted(set(times))
        or not 1 <= t < len(h)
        or tuple(h[t][1:3]) != tuple(edits[0][1])
        or not row["suffix"]
    ):
        raise ValueError("wrong branch")
    path = h[:t] + row["suffix"]
    if any(
        i >= len(path)
        or path[i][0]
        or path[i][3]
        or tuple(path[i][1:3]) != tuple(m)
        or tuple(m) == tuple(a)
        for i, a, m in edits
    ):
        raise ValueError("wrong edited action")
    if games.ev.arena.result(g["board"], g["first"], path) != row["score"]:
        raise ValueError("wrong result")
    return path, row["score"]


def describe(v, m, a):
    g = Guard(v, Evidence(v.history))
    sacrificed = attack_cost.contacts(g, m) - attack_cost.contacts(g, a)
    opened = attack_cost.counters(g, a) - attack_cost.counters(g, m)
    return {
        "stake": attack_cost.at_stake(g, m),
        "lost": sorted(sacrificed),
        "opened": sorted(opened),
    }


def divergence(base, g, row, h, policy):
    """164 can only reject or redirect existing 163 interventions.

    Thus the first difference, if any, must occur at a recorded 163 change.
    Every changed game is then run from the opening without a reference trace.
    """
    incumbent = pursuit_trap.Combined(base)
    candidate = policy(base)
    f = g["first"]
    own = private_setup(g["board"], 0)
    offers = []
    for t, old, prev in row.get("edits", ()):
        prefix = h[:t]
        v = reconstruct(own, 0, f, prefix)
        m, a = tuple(old), tuple(prev)
        if incumbent.change(v, m) != a:
            raise ValueError("different frozen decision")
        offers.append(describe(v, m, a))
        q = candidate.change(v, m) or m
        if q == a:
            continue
        for agent, expected in ((incumbent, a), (candidate, q)):
            match.verify_choice(
                agent,
                match.test_views(v, f, prefix),
                None,
                (expected, advance140.State()),
            )
        return offers, t, q
    return offers, None, None


@torch.no_grad()
def run(job, *, policy=attack_cost.Player):
    g, r = job
    h, _ = line(g, r)
    base = games.ev.web.player
    offers, t, q = divergence(base, g, r, h, policy)
    info = {k: g[k] for k in KEYS}
    info["offers"] = offers
    if t is None:
        return info
    new = strict.run((g, None), policy=policy)
    path, _ = line(g, new)
    if path[:t] != h[:t] or tuple(path[t][1:3]) != q:
        raise ValueError("different live divergence")
    return dict(info, ply=t, alternative=new)


def read(path, paths):
    with path.open() as src:
        for (g, r), record in zip(source(paths), map(json.loads, src), strict=True):
            if any(g[k] != record[k] for k in KEYS):
                raise ValueError("wrong candidate")
            h, y = line(g, r)
            t = record.get("ply")
            offers = record["offers"]
            edits = r.get("edits", [])
            if t is None:
                if "alternative" in record or len(offers) != len(edits):
                    raise ValueError("missing divergence")
                yield g, r, record, h, y, h, y
                continue
            new = record["alternative"]
            if (
                any(new[k] != g[k] for k in KEYS)
                or not offers
                or len(offers) > len(edits)
                or edits[len(offers) - 1][0] != t
            ):
                raise ValueError("misaligned fork")
            p, z = line(g, new)
            if h[:t] != p[:t] or h[t] == p[t]:
                raise ValueError("wrong divergence")
            yield g, r, record, h, y, p, z


def consequences(g, h, t):
    costs = strict.metrics(g, h, t)
    v = reconstruct(private_setup(g["board"], 0), 0, g["first"], h[:t])
    if len(h) > t + 1:
        e = h[t + 1]
        if e[3] in (1, 3):
            rank = v.board[attack_cost.origin(e[2], h[t][1:3])]
            costs["senior"] += 7 <= rank <= 9
            costs["senior_trade"] += 7 <= rank <= 9 and e[3] == 3
    if len(h) > t + 2:
        m = h[t + 2]
        costs["raid"] += m[2] < 30 and m[3] in (1, 4)
    return costs


def report(path, paths):
    scores = [[], [], []]
    costs = [Counter(), Counter()]
    kinds = Counter()
    for g, r, record, h, y, p, z in read(path, paths):
        for a, x in zip(scores, (g["score"], y, z), strict=True):
            a.append(x)
        if "ply" not in record:
            continue
        t = record["ply"]
        m = r["edits"][len(record["offers"]) - 1][1]
        route = "keep" if m == p[t][1:3] else "redirect"
        mode = "rescue" if record["offers"][-1]["stake"] else "chase"
        for k in (route, mode, ("first", "second")[g["first"]]):
            kinds[k] += 1
            kinds[k + "_delta"] += z - y
        for c, events in zip(costs, (h, p), strict=True):
            c.update(consequences(g, events, t))
        print(g["group"], g["game"], g["side"], t + 1, mode, route, y, z)
    for name, ys in zip(("140", "163", "164"), scores, strict=True):
        print(name, [ys.count(x) for x in (1, 0.5, 0)], summary(ys, scores[0], 8))
    print("vs 163", summary(scores[2], scores[1], 8))
    print("forks", dict(kinds))
    for c in costs:
        print(dict(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--report", action="store_true")
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--forecast", action="store_true")
    variants.add_argument("--plan", action="store_true")
    opts = p.parse_args()
    if not opts.report:
        policy = response_cost.Player if opts.forecast else attack_cost.Player
        if opts.plan:
            policy = exit_cost.Player
        games.write(
            opts.output, opts.workers, partial(run, policy=policy), source(opts.paths)
        )
    report(opts.output, opts.paths)
