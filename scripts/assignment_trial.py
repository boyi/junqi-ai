"""Exchange just the bomb doing the attacking. Mirror every changed game."""

import argparse
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models.strike import LIMIT
from junqi.search import assignment
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import strike_rows, strike_trial

SPLITS = {
    "train": strike_rows.SPLITS["train"],
    "past": (*strike_rows.SPLITS["past"], *games.STRIKE),
    "fresh": games.ASSIGN,
}


def roles(paths, split):
    for name, path in zip(SPLITS[split], paths, strict=True):
        for g in games.stream(path):
            if g["group"] != name:
                raise ValueError("wrong cohort")
            for s in (0, 1):
                yield match.role(g, s)


def offers(own, first, h):
    mem = Memory(own, 0, first)
    for k, e in enumerate(h[:LIMIT]):
        s, i, j, *_ = e
        if not s and mem.board[i] == 10 and mem.board[j] == -13:
            choice = assignment.swap(mem.decision(), (i, j))
            if choice:
                yield k, *choice
        mem.push(e)


@torch.no_grad()
def run(g):
    base = games.ev.web.player
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    row = {
        "key": [g[k] for k in ("group", "game", "side", "first")],
        "base": g["score"],
        "score": g["score"],
    }
    possible = list(offers(own, f, h))
    if not possible:
        return row
    candidate = assignment.Player(base, "both")
    hit = strike_trial.audit(candidate, own, f, h, possible)
    if not hit:
        return dict(row, blocked=True)
    k, kind = hit
    # Commit to one direction before re-playing from the initial position.
    line, y, *_ = games.verified(b, f, lambda: (assignment.Player(base, kind), base))
    move = next(m for t, m, _ in possible if t == k)
    if line[:k] != h[:k] or line[k][:3] != [0, *move]:
        raise ValueError("different intervention")
    return dict(row, ply=k, kind=kind, suffix=line[k:], score=y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=SPLITS)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, roles(a.paths, a.split))
