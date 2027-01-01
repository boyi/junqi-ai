"""Independent trials of the two legal actions selected by the reflection test."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import process_time

import torch
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.search import opening_vote as vote
from junqi.search.reflection import action
from scripts import reexposure_games as games
from scripts import reexposure_match as match


def jobs(group=games.REFLECT):
    for tag, n, b, f in games.jobs(group):
        for side in (0, 1):
            board, first, _ = games.orient(b, f, [], side)
            yield (tag, n, side, first), board


def prefix(base, b, f):
    if not f:
        return []
    first, _ = base.step(private_setup(b, 1), 1, 1, [])
    return [Game(b, 1).step(first)]


def verify(base, v, h, old, post, offer, gains):
    inputs = list(match.test_views(v, len(h), h))
    if len(inputs) != 2:
        raise ValueError("missing physical seat")
    # Every draw is replayed in both seats. On the first one, independently
    # recompute the live action and plan in both physical orientations.
    if not offer:
        match.verify_choice(vote.Player(base), inputs, None, (old, post))
        return
    a, b = offer.leader, offer.revision
    u = vote.mirror(v)
    other = (action(a), action(b))
    if vote.forecast(base, u, other) != gains:
        raise ValueError("forecast changed after reflection")
    expected = {"leader": a, "revision": b, "paired": b if vote.prefer(gains) else a}
    for mode, m in expected.items():
        match.verify_choice(vote.Player(base, mode), inputs, None, (m, post))


@torch.no_grad()
def run(job):
    key, b = job
    f = key[3]
    base = games.ev.web.player
    h = prefix(base, b, f)
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    m, post = base.step(own, 0, f, h)
    start = process_time()
    offer, reason = vote.inspect(base, v, m, post)
    mid = process_time()
    gains = vote.forecast(base, v, (offer.leader, offer.revision)) if offer else None
    end = process_time()
    verify(base, v, h, m, post, offer, gains)
    row = {
        "key": key,
        "prefix": h,
        "old": m,
        "reason": reason,
        "seconds": [mid - start, end - mid],
    }
    if not offer:
        return row
    a, c = offer.leader, offer.revision
    if m not in (a, c):
        raise ValueError("missing original move")
    mode = "revision" if m == a else "leader"
    candidate = c if m == a else a
    if (c if vote.prefer(gains) else a) == candidate:
        mode = "paired"
    line, y, *_ = games.verified(b, f, lambda: (vote.Player(base, mode), base))
    if line[:f] != h or line[f][:3] != [0, *candidate]:
        raise ValueError("different live opening")
    return dict(row, offer=asdict(offer), gains=gains, played=mode, line=line, score=y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    cohort = p.add_mutually_exclusive_group()
    cohort.add_argument(
        "--value", dest="group", action="store_const", const=games.VALUE
    )
    cohort.add_argument(
        "--distill", dest="group", action="store_const", const=games.DISTILL
    )
    p.set_defaults(group=games.REFLECT)
    args = p.parse_args()
    games.write(
        args.output,
        args.workers,
        run,
        jobs(args.group),
    )
