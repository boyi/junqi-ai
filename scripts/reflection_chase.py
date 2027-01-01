"""Replay the first public capture in 172 game 13 against natural alternatives."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import opening_vote as vote
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from scripts import press_games
from scripts import reexposure_games as games

OWN = (
    4,
    6,
    5,
    1,
    3,
    7,
    0,
    2,
    0,
    5,
    10,
    8,
    0,
    9,
    10,
    3,
    0,
    4,
    0,
    2,
    6,
    1,
    7,
    3,
    11,
    2,
    1,
    11,
    12,
    11,
)
EVENT = [1, 27, 32, 1, -1, -1]
LEADER = (43, 38)
REVISION = (39, 38)


def archive(paths):
    if len(paths) != 6:
        raise ValueError("need six previous opening batches")
    for split, part in zip(
        ("fit", "check", "test"), (paths[:4], paths[4:5], paths[5:]), strict=True
    ):
        for g in press_games.controls(part, split):
            if g["first"]:
                yield g


def armies(rows):
    """Count an opposing army once, even if it opened against two other layouts."""
    played = {}
    for g in rows:
        half = tuple(g["board"][:30])
        s, i, j = g["events"][0][:3]
        m = i, j
        if s != 1 or played.setdefault(half, m) != m:
            raise ValueError("different opening with same private army")
    return played


def select(played):
    counts = Counter()
    result = []
    for b, m in played.items():
        rank = -b[27]
        if m == (27, 32) and rank in (7, 8, 9) and counts[rank] < 4:
            counts[rank] += 1
            result.append((rank, counts[rank], list(b) + list(OWN)))
    if counts != Counter({7: 4, 8: 4, 9: 4}):
        raise ValueError("missing opponent stratum")
    return result


def follow(h):
    """Follow the attacker, stopping at death or the end of the first eight plies."""
    if h[0] != EVENT:
        raise ValueError("different first attack")
    loc = 32
    won = 0
    for s, i, j, c, *_ in h[1:8]:
        if s and i == loc:
            if c in (2, 3):
                return won, True
            loc = j
            won += c in (1, 4)
        if not s and j == loc and c in (1, 3):
            return won, True
    return won, False


@torch.no_grad()
def replay(job):
    rank, index, b = job
    base = games.ev.web.player
    v = reconstruct([0] * 30 + list(OWN), 0, 1, [EVENT])
    if supported(Evidence(v.history))[32] != {6, 7, 8, 9}:
        raise ValueError("wrong public support")
    result = {"rank": rank, "index": index}
    for key, player, expected in (
        ("leader", base, LEADER),
        ("paired", vote.Player(base, "paired"), REVISION),
    ):
        if private_setup(b, 0) != [0] * 30 + list(OWN):
            raise ValueError("different own formation")
        h, y, *_ = games.verified(b, 1, lambda agent=player: (agent, base))
        if h[0] != EVENT or tuple(h[1][1:3]) != expected:
            raise ValueError("different live opening")
        later, removed = follow(h)
        result[key] = {"score": y, "follow": later, "removed": removed}
    return result


def report(rows):
    for rank in (7, 8, 9, None):
        part = [r for r in rows if rank is None or r["rank"] == rank]
        print(
            rank,
            len(part),
            {
                mode: {
                    field: sum(r[mode][field] for r in part)
                    for field in ("score", "follow", "removed")
                }
                for mode in ("leader", "paired")
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    played = armies(archive(args.paths))
    print(
        "F3",
        len(played),
        Counter(-b[27] for b, m in played.items() if m == (27, 32)),
        flush=True,
    )
    games.write(args.output, args.workers, replay, select(played))
    with args.output.open() as src:
        report(list(map(json.loads, src)))
