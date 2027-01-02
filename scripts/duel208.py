"""Paired from-opening evaluation on both seats, including all defence plans."""

import argparse
import json
from pathlib import Path

from junqi.models.flag_signal import draws
from junqi.search import sample208 as policy
from junqi.search.evidence import Evidence
from scripts import archive204, scan208
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending


def panel_at(row, n, offset=0):
    all_votes = tuple(map(tuple, row["ballots"]))
    good = tuple(map(tuple, row["approved"]))
    if (
        len(all_votes) != 10
        or n not in (1, 5)
        or offset not in (0, 5)
        or not set(good) <= set(all_votes)
    ):
        raise ValueError("bad survey")
    group = all_votes[offset : offset + n]
    return policy.Panel(group, tuple(m for m in good if m in group))


def survey(job, record):
    key, _b, _f, h, _ = job
    if record["key"] != list(key):
        raise ValueError("wrong view")
    last = 0
    for row in record["rows"]:
        ply = row["ply"]
        if (
            not last < ply <= len(h)
            or h[ply - 1][0]
            or h[ply - 1][1:3] != row["original"]
        ):
            raise ValueError("bad source move")
        last = ply
        panel_at(row, 5)
        yield row


def confirm(v, old, p, b, f, prefix):
    actor = player().actor
    n = len(p.ballots)

    def compare(u, reference, expected):
        if policy.panel(actor, u, reference, n=n) != expected:
            raise ValueError("different masked decision")

    compare(policy.mirror(v), policy.action(old), p.reflected())
    live = tuple(Evidence(v.history).at.values())
    profiles = set()
    seen = set()
    for a in (b, *draws(v, 4, 20800 + len(prefix))):
        if tuple(a) in seen:
            continue
        for args in unchanged(v, a, f, prefix):
            compare(policy.reconstruct(*args), old, p)
        seen.add(tuple(a))
        profiles.add(tuple(a[i] for i in live))
        if len(seen) == 3:
            break
    return len(seen) - 1, len(profiles) - 1


def play(job, rows, n):
    key, b, f, h, y = job
    proposals = {r["ply"]: panel_at(r, n) for r in rows}
    if not any(p.offer() for p in proposals.values()):
        return {"score": y, "screen": False}

    def make():
        return policy.Player(player(), n), player()

    line, z, left, right = games.verified(b, f, make)
    change = left[0].change
    if change != right[0].change:
        raise ValueError("seat changed intervention")
    if change is None:
        if line != h or y != z:
            raise ValueError("unexplained change")
        return {"score": y, "screen": True}
    k, old, m, p = change
    if (
        proposals.get(k + 1) != p
        or p.offer() != m
        or line[:k] != h[:k]
        or tuple(h[k][1:3]) != old
        or tuple(line[k][1:3]) != m
        or m == old
    ):
        raise ValueError("wrong first change")
    v = next(v for i, v, _ in archive204.decisions(b, f, h) if k == i)
    boards, profiles = confirm(v, old, p, b, f, h[:k])
    print(key, n, k + 1, old, m, y, z, flush=True)
    return {
        "score": z,
        "screen": True,
        "ply": k + 1,
        "move": m,
        "old": old,
        "tail": line[k:],
        "end": ending(b, f, line),
        "boards": boards,
        "profiles": profiles,
    }


def run(pair):
    job, record = pair
    rows = list(survey(job, record))
    return {
        "key": job[0],
        "base": job[-1],
        "one": play(job, rows, 1),
        "five": play(job, rows, 5),
    }


def pairs(source, trace):
    with trace.open() as stream:
        yield from zip(source, map(json.loads, stream), strict=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    jobs = list(pairs(scan208.source(a.source, a.dev), a.trace))
    games.write(a.out, a.workers, run, jobs)
