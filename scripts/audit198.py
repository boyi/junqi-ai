"""Audit final decisions using only the losing player's prior information."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import extended_defence

from junqi.envs.game import private_setup, reconstruct
from junqi.models import gate_return
from junqi.search import intercept
from junqi.search.rescue import Defence
from scripts import fresh198, pairs197
from scripts.fresh198 import games
from scripts.last192 import ending


def review(r):
    b, f, h, y = (r[x] for x in ("board", "first", "events", "score"))
    if games.ev.arena.result(b, f, h) != y:
        raise ValueError("invalid score")
    end = ending(b, f, h)
    if y == 0.5:
        return end, []
    b, f, h = games.orient(b, f, h, int(y))
    own = private_setup(b, 0)
    k = len(h) - 1 - h[-1][0]
    rows = []
    for depth in (1, 2, 3):
        if k < 0:
            break
        v = reconstruct(own, 0, f, h[:k])
        old = tuple(h[k][1:3])
        d = Defence(v)
        lost = extended_defence(v.board, d.masks, v.quiet, old, depth, False, 100000)
        covered = intercept.holds(d, v.actions, depth)
        if old in covered and (lost or depth == 1):
            raise ValueError("contradictory certificates")
        if old in covered:
            # A later choice can still stray from a valid defence.
            covered = set()
        rows.append((depth, k + 1, old, lost, sorted(covered)))
        k -= 2
    return end, rows


def verify_branches(r):
    jobs = []
    for seat in (0, 1):
        b, f, h = games.orient(r["board"], r["first"], r["events"], seat)
        t = fresh198.confirmed(private_setup(b, 0), f, h)
        if t is not None:
            y = 1 - r["score"] if seat else r["score"]
            jobs.append(((r["block"], r["first"], seat), b, f, h, y, t))
    for job, row in zip(jobs, r["branches"], strict=True):
        pairs197.audit(job, row, fresh198.player().actor, gate_return.identified)


def report(path):
    games.ev.web.setup()
    results = Counter()
    screens = []
    with path.open() as src:
        for i, (job, r) in enumerate(
            zip(fresh198.schedule(), map(json.loads, src), strict=True), 1
        ):
            if job != (r["block"], tuple(r["styles"]), r["board"], r["first"]):
                raise ValueError("different opening")
            end, rows = review(r)
            results[end] += 1
            for depth, k, old, lost, opts in rows:
                results[depth, lost, bool(opts)] += 1
                if opts:
                    print("defence", i, k, old, depth, lost, opts)
            verify_branches(r)
            screens.extend(r["branches"])
    print(results)
    print("screens", len(screens), "trials", sum(r.get("take", False) for r in screens))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    report(p.parse_args().path)
