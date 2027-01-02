"""Check lost games separately from the prospective comparison. One ply = one move."""

import argparse
from collections import Counter
from pathlib import Path

from junqi._engine import Game, coverage_status, extended_defence

from junqi.envs.game import private_setup, reconstruct
from junqi.search import blockade
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from scripts.fresh192 import read


def ending(b, f, line):
    g = Game(b, f)
    for event in line:
        if g.step(tuple(event[1:3])) != event:
            raise ValueError("bad event")
    return g.result()[1]


def defend(v, old, depth):
    check(v)
    if old not in v.actions:
        raise ValueError("bad original")
    d = Defence(v)

    def holds(m):
        return coverage_status(v.board, d.masks, v.quiet, m, depth, 50000)

    status = holds(old)
    lost = extended_defence(v.board, d.masks, v.quiet, old, depth, False, 50000)
    if status and lost:
        raise ValueError("contradictory certificates")
    good = [m for m in v.actions if m != old and holds(m)] if not status else []
    return status, lost, good, [m for m in good if m in d.guard.allowed]


def unresolved(v, depth):
    """The complement of a public loss proof is not a survival guarantee."""
    check(v)
    d = Defence(v)
    return [
        m
        for m in v.actions
        if not extended_defence(v.board, d.masks, v.quiet, m, depth, False, 1000000)
    ]


def losses(own, first, line):
    # Only the time of the audit depends on the ending. The decision test
    # takes the same inputs as the policy and has no access to the future.
    k = len(line) - 1 - line[-1][0]
    for depth in (1, 2, 3):
        if k < 0:
            break
        v = reconstruct(own, 0, first, line[:k])
        old = tuple(line[k][1:3])
        if depth == 1:
            safe = [m for m in v.actions if not blockade.analyze(v, m).can_lose]
            if old in safe:
                raise ValueError("actual loss outside the public model")
        else:
            safe = None
        status, lost, options, allowed = defend(v, old, depth)
        yield k, old, safe, status, lost, options, allowed
        k -= 2


def report(rows):
    for name, subset in [
        ("total", rows),
        *((s, [r for r in rows if r["layout"] == s]) for s in ("screen", "reserve")),
        *((f, [r for r in rows if r["first"] == f]) for f in (0, 1)),
    ]:
        print(name, *(Counter(r[key] for r in subset) for key in ("before", "score")))
    print("entries", [(i, r["entries"]) for i, r in enumerate(rows, 1) if r["entries"]])
    ends = Counter()
    for i, r in enumerate(rows, 1):
        b, f, line = r["board"], r["first"], r["events"]
        why = ending(b, f, line)
        ends[r["score"], why] += 1
        if r["score"]:
            continue
        for k, old, safe, status, lost, options, allowed in losses(
            private_setup(b, 0), f, line
        ):
            if safe or options or status:
                print(
                    i,
                    why,
                    "ply",
                    k + 1,
                    old,
                    "safe",
                    safe,
                    "covered",
                    status,
                    "forced loss",
                    lost,
                    "alternatives",
                    options,
                    "allowed",
                    allowed,
                )
    print(ends)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    report(list(read(p.parse_args().source)))
