"""Paired trials from the opening. Screen controls before replaying with real plans."""

import argparse
from dataclasses import asdict
from pathlib import Path

from junqi.envs.game import reconstruct
from junqi.models.flag_signal import draws
from junqi.search import exchange211 as policy
from junqi.search.evidence import Evidence
from junqi.search.opening_vote import mirror
from junqi.search.reflection import action
from scripts import archive204, field211
from scripts.branch_audit import unchanged
from scripts.duel210 import Cached
from scripts.fresh198 import games, player
from scripts.last192 import ending


def screen(job):
    _, b, f, h, _ = job
    pool = {}
    for k, v, old in archive204.decisions(b, f, h):
        if q := policy.propose(player().actor, v, old):
            pool[k] = q
    return pool


def verify(job, record):
    k, old, q, scores, _ = record
    _, b, f, h, _ = job
    actor = player().actor
    v = next(v for t, v, _ in archive204.decisions(b, f, h) if t == k)
    other = mirror(v)
    if (
        policy.propose(actor, other, action(old)) != q.reflected()
        or policy.compare(actor, other, action(old), q.reflected()) != scores
    ):
        raise ValueError("left and right disagree")
    tokens = tuple(Evidence(v.history).at.values())
    profiles = {tuple(b[i] for i in tokens)}
    for board in draws(v, 12, 211000 + k):
        profile = tuple(board[i] for i in tokens)
        if profile in profiles:
            continue
        for args in unchanged(v, board, f, h[:k]):
            masked = reconstruct(*args)
            if (
                policy.propose(actor, masked, old) != q
                or policy.compare(actor, masked, old, q) != scores
            ):
                raise ValueError("decision changed under equivalent hidden ranks")
        profiles.add(profile)
        if len(profiles) == 3:
            break
    return len(profiles) - 1


def run(job):
    key, b, f, h, y = job
    pool = screen(job)
    row = {"key": key, "base": y, "eligible": [k + 1 for k in pool]}
    if not pool:
        return row
    allies, opponent = Cached(player()), Cached(player())
    trial = None
    for mode in policy.MODES:

        def make(mode=mode):
            return policy.Player(allies, mode), opponent

        line, z, left, right = games.verified(b, f, make)
        r = left[0].record
        if r != right[0].record:
            raise ValueError("changed on swap")
        here = r[:3] if r else None
        if mode == "prior":
            trial = here
        if here != trial:
            raise ValueError("different decision points")
        if r is None:
            if line != h or z != y:
                raise ValueError("unexplained divergence")
            continue
        k, old, q, scores, index = r
        if old != tuple(h[k][1:3]) or pool.get(k) != q or h[:k] != line[:k]:
            raise ValueError("inconsistent prefix or proposal")
        if mode == "search":
            row["profiles"] = verify(job, r)
            row["scores"] = scores
        row.update(ply=k + 1, offer=asdict(q))
        if index:
            if tuple(line[k][1:3]) != q.options[index - 1]:
                raise ValueError("wrong intervention")
            row[mode] = {
                "index": index,
                "tail": line[k:],
                "end": ending(b, f, line),
                "score": z,
            }
        elif line != h or z != y:
            raise ValueError("rejected proposal changed play")
    if trial:
        print(
            key,
            row["ply"],
            y,
            row["prior"]["score"],
            row.get("search", {}).get("score", "keep"),
            flush=True,
        )
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.out, a.workers, run, field211.source(a.source, a.dev))
