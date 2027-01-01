"""Verify matched games, fixed route counts, and masked policies in both seats."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from junqi._engine import moves

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import advance140, margin, paired_reserve
from junqi.search import raid_cost as raid
from junqi.search.evidence import Evidence, combat
from scripts import column_games, margin_scan
from scripts import margin_follow as follow
from scripts import margin_gamescore as score
from scripts import margin_rows as rows
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary

ev = score.ev


def succeeds(board, path):
    b = list(board)
    if not 1 <= b[path[0]] <= 10 or b[path[-1]] != -12:
        return False
    for i, j in itertools.pairwise(path):
        if (i, j) not in moves(b, 0):
            return False
        if b[j] and combat(b[i], -b[j]) != (4 if j == path[-1] else 1):
            return False
        b[i], b[j] = 0, b[i]
    return True


def witnesses(v, q, worlds, decision):
    """Replay each reported path on actual sampled ranks without the bit masks."""
    at = Evidence(v.history).at
    for move, p in ((q.old, decision.old), (q.new, decision.new)):
        boards = []
        i, j = move
        for w in worlds:
            b = list(v.board)
            b[i], b[j] = 0, b[i]
            for cell, token in at.items():
                b[cell] = w[token]
            boards.append(b)
        seen = {}
        for d, (a, c) in enumerate(zip(p.lead, p.backup, strict=True), 1):
            if a.count < c.count or (c.count and a.path[:1] == c.path[:1]):
                raise ValueError("repeated mover or unordered pressure")
            for x in (a, c):
                if not x.path and not x.count:
                    continue
                if not 2 <= len(x.path) <= d + 1 or not x.count:
                    raise ValueError("invalid deadline")
                if x.path not in seen:
                    seen[x.path] = sum(succeeds(w, x.path) for w in boards)
                if seen[x.path] != x.count:
                    raise ValueError("bad route count")


def decisions(d):
    return {k: d.rescue(k) for k in raid.MODES}


def masked(base, v, q, args):
    prior = paired_reserve.sample(
        base.actor, base.base.nets, v, count=raid.DRAWS, seed=raid.SEED
    )
    d = raid.compare(v, q, prior)
    witnesses(v, q, prior, d)
    _, _, f, h = args
    worlds = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=16003)
    if len(worlds) != 12:
        raise ValueError("incomplete substitution")
    probes = [args]
    for i, w in enumerate(worlds):
        both = list(unchanged(v, w, f, h))
        if not i:
            probes.extend(both)
    for inputs in probes:
        current = reconstruct(*inputs)
        if current != v or raid.assess(base, current, q) != d:
            raise ValueError("different pressure")
        for mode in ("support", "priority"):
            m, z = raid.Player(base, mode).step(*inputs)
            if z != margin.State(advance140.State(), True) or rotate(m, inputs[1]) != (
                q.new if d.rescue(mode) else q.old
            ):
                raise ValueError("different policy move")
    return d


@torch.no_grad()
def record(job):
    g, r = job
    if any(g[k] != r[k] for k in ("group", "game")) or g["score"] != r["base"]:
        raise ValueError("different controls")
    b, f, h = g["board"], g["first"], g["events"]
    s = r["offer"]
    if margin_scan.scan(g)["offer"] != s:
        raise ValueError("not the first proposal")
    out = {k: r[k] for k in ("group", "game", "base")}
    if not s or r.get("blocked"):
        if any(k in r for k in ("other", "liability", "suffix")) or (
            not s and r.get("blocked")
        ):
            raise ValueError("unexpected intervention")
        # Verify a claimed veto using a full replay with plan state.
        if s and score.run_game(g) != r:
            raise ValueError("plan veto mismatch")
        return dict(**out, blocked=bool(s))
    v, q = rows.unpack(r)
    t = len(v.history)
    line = r["suffix"]
    tails = h[t:], line
    if (
        s["prefix"] != h[:t]
        or line[0][:4] != [0, *q.new, 0]
        or ev.arena.result(b, f, h[:t] + line) != r["other"]
        or [score.lost(v, x) for x in tails] != r["liability"]
    ):
        raise ValueError("wrong continuation")
    either = [
        loss or follow.two_turns(s, x)
        for loss, x in zip(r["liability"], tails, strict=True)
    ]
    return dict(**out, ply=t, other=r["other"], liability=r["liability"], either=either)


@torch.no_grad()
def verify(job):
    out = record(job)
    if "other" not in out:
        return out
    g, r = job
    v, q = rows.unpack(r)
    base = ev.web.player
    args = (private_setup(g["board"], 0), 0, g["first"], r["offer"]["prefix"])
    d = masked(base, v, q, args)
    alt = raid.assess(base, v, q, seed=16002)
    return dict(
        **out,
        detail=asdict(d),
        take=decisions(d),
        repeat=decisions(alt),
    )


def wdl(scores):
    return [scores.count(x) for x in (1, 0.5, 0)]


def report(items):
    base = [r["base"] for r in items]
    pairs = [r for r in items if "take" in r]
    print(
        "base",
        wdl(base),
        "pairs",
        len(pairs),
        "blocked",
        sum(r.get("blocked", False) for r in items),
    )
    for mode in ("always", *raid.MODES):

        def take(r, mode=mode):
            return "take" in r and (mode == "always" or r["take"][mode])

        active = [r for r in pairs if take(r)]
        values = [r["other"] if take(r) else r["base"] for r in items]
        delta = [
            int(r["either"][0]) - int(r["either"][1]) if take(r) else 0 for r in items
        ]
        print(
            mode,
            len(active),
            wdl(values),
            summary(values, base, 4),
            "flips",
            sum(
                mode != "always" and r["take"][mode] != r["repeat"][mode] for r in pairs
            ),
            "immediate/second",
            *[
                [sum(x[k][0] for x in pairs), sum(x[k][int(take(x))] for x in pairs)]
                for k in ("liability", "either")
            ],
            "saved/added",
            delta.count(1),
            delta.count(-1),
            summary(delta, [0] * len(items), 4)["ci"],
            flush=True,
        )


def run(control, rescue, output, group, workers):
    controls = column_games.source([control], True, (group,))
    items = []
    with (
        rescue.open() as src,
        output.open("x") as dst,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for r in pool.map(verify, zip(controls, map(json.loads, src), strict=True)):
            print(json.dumps(r, separators=(",", ":")), file=dst, flush=True)
            items.append(r)
    report(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("control", "rescue", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--group", choices=("158", "159", "160"), default="160")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
