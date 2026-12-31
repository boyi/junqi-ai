"""Audit all endings, conditional threats and paired regressions after play."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from scripts import partition_audit, rail_check, rail_eval, rail_filter, return_audit

verify = partition_audit.report
pe = rail_eval.pe
rail = rail_eval.rail
arena = pe.arena
MODES = ("base", *rail.MODES, "screened")


def games(runs, source):
    jobs = pe.ev.jobs(pe.ev.datasets(runs))
    with source.open() as f:
        for j, row in zip(jobs, map(json.loads, f), strict=True):
            if (row["group"], row["game"]) != j[:2]:
                raise ValueError("mispaired game")
            yield j, row


def ending(actor, r, h):
    counts = partition_audit.count(actor, r, h)
    # Count an actual long-range rail entry only when another move at that
    # decision guaranteed survival, even if the policy did not intervene.
    if len(h) >= 4 and h[-1][0] == 1 and h[-1][3] == 4:
        attack, step = h[-3], h[-1]
        if attack[1] < 30 and attack[2] == step[1] == step[2] - 5:
            v = reconstruct(private_setup(r["board"], 0), 0, r["first"], h[:-4])
            d = rail.Defence(v)
            if d.check(v.actions, 2, True):
                if d.check([tuple(h[-4][1:3])], 2, True):
                    raise ValueError("lost under claimed protection")
                counts["rail_loss"] = 1
    return counts


def earliest(version, r, offers, mode, d):
    k = next((t for t, c in offers.items() if c.accept(mode)), None)
    if d is not None:
        t = d["at"]
        if t not in offers or not offers[t].accept(mode):
            raise ValueError("unapproved branch")
    if k != (d or {}).get("at"):
        # Earlier offers may have conflicted with a pending commitment.
        _, actual, _, line, _ = pe.play(version, r, mode, offers, strategy=rail)
        if (len(actual.root.history) if actual else None) != (d or {}).get(
            "at"
        ) or line != verify.path(r, d):
            raise ValueError("unreproducible veto")


def audit_signals(actor, c, mode, board):
    # Different policies can play the same move for different reasons.
    risks = rail_filter.risks(actor, c, mode)
    if not risks:
        raise ValueError("no qualifying signal")
    cells = {r.cell for r in risks}
    scoped = replace(c, signals=tuple(s for s in c.signals if s.source in cells))
    risk = max(risks, key=lambda x: x.weight)
    token = pe.cover.Evidence(c.root.history).at[risk.cell]
    counts = rail_check.verify(scoped, board)
    counts.update(estimated=risk.weight, engineer=int(board[token] == -1))
    return counts


def comparable(branch):
    """Live replies are pairs of tuples, saved replies are JSON arrays."""
    follow = branch["follow"]
    if follow is None:
        return branch
    return {**branch, "follow": [list(m) for m in follow]}


@torch.no_grad()
def compare(item):
    (_g, _i, version, r), row = item
    actor = pe.controller(version).actor
    h = r["events"]
    own = private_setup(r["board"], 0)
    offers = pe.screen(actor, own, r["first"], h, strategy=rail)
    if row["offers"] != [rail_eval.describe(c) for c in offers.values()]:
        raise ValueError("different signals")
    if verify.score(r, h) != r["score"] or set(row["trials"]) - set(rail.MODES):
        raise ValueError("invalid control or policy")
    base = ending(actor, r, h)
    results = {"base": (r["score"], base)}
    cache = {}
    original = None
    first = row["trials"].get("joint")
    for mode in MODES[1:]:
        if mode == "screened":
            branch = rail_filter.reconsider(version, r, actor, offers, first)
        else:
            branch = row["trials"].get(mode)
            earliest(version, r, offers, mode, branch)
        if not branch:
            results[mode] = results["base"]
            continue
        t = branch["at"]
        c = offers[t]
        line = verify.path(r, branch)
        score = verify.score(r, line)
        if (
            score != branch["score"]
            or tuple(line[t][1:3]) != c.move
            or (score == 0 and len(line) <= t + 4)
        ):
            raise ValueError("invalid defence")
        if t not in cache:
            counts = ending(actor, r, line)
            counts.update(
                changed=1,
                hold_three=c.holds_three,
                follow=verify.verify_response(actor, own, r, c, branch),
            )
            if original is None:
                original = return_audit.labels(own, r["first"], h)
            new = return_audit.labels(own, r["first"], line)
            for key in original.keys() | new.keys():
                if new[key] != original[key]:
                    counts["delta_" + key] += new[key] - original[key]
            cache[t] = (branch, counts)
        prev, counts = cache[t]
        if comparable(prev) != comparable(branch):
            raise ValueError("same defence followed by different play")
        stat = counts.copy()
        if mode == "screened":
            stat["deferred"] = int(t != first["at"])
        stat.update(audit_signals(actor, c, mode, r["board"]))
        results[mode] = (score, stat)
    return results


def summary(rows):
    base = [x["base"][0] for x in rows]
    table = {}
    for m in MODES:
        scores, counts = zip(*(r[m] for r in rows), strict=True)
        total = Counter()
        for c in counts:
            total.update(c)
        table[m] = {
            **arena.replan_eval.summary(scores, base, 4),
            "wdl": [scores.count(k) for k in (1, 0.5, 0)],
            "audit": total,
        }
    return table


def run(runs, source, output, workers):
    arena.search.setup()
    work = list(games(runs, source))
    batches = defaultdict(list)
    with ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool:
        for n, (((g, i, v, r), d), results) in enumerate(
            zip(work, pool.map(compare, work, chunksize=4), strict=True), 1
        ):
            held = {"134": "fresh", "134b": "reserve"}
            batches[held.get(g, v)].append(results)
            if g not in held:
                batches["history"].append(results)
            if n % 128 == 0:
                print(n, flush=True)
    stats = {g: summary(rows) for g, rows in batches.items()}
    with output.open("x") as f:
        json.dump(stats, f, indent=2)
    for g, tab in stats.items():
        for m, x in tab.items():
            print(g, m, x["wdl"], x["diff"], x["audit"]["rail_loss"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    for name in ("source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
