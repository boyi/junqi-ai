"""Local counts on consented 114 games. No boards or per-game outputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import bomb_cover204 as cover
from junqi.search.reserve204 import Reserve
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def query(base, own, seat, f, h):
    before, state = base.step(own, seat, f, h)
    defence, post = cover.Player(base).step(own, seat, f, h)
    other = Reserve(base)
    after, _ = other.step(own, seat, f, h)
    return (
        tuple(rotate(a, seat) for a in (before, defence, after)),
        state,
        post,
        other.trial,
    )


def counts(base, b, f, h):
    totals = Counter(games=1)
    own = private_setup(b, 0)
    mem = Memory(own, 0, f)
    a, t, line = games.orient(b, f, h, 1)
    for k, e in enumerate(h):
        if not e[0]:
            v = mem.decision()
            reply = bool(k and h[k - 1][3] == 1)
            if v.board[e[1]] == 10:
                totals["bomb_moves"] += 1
                if e[3]:
                    totals["bomb_attacks"] += 1
                    if reply and e[2] == h[k - 1][2]:
                        totals["bomb_replies"] += 1
                if cover.danger(v, tuple(e[1:3])):
                    totals["recorded_alarm"] += 1
            # Both experimental decisions require a successful enemy capture.
            if reply:
                totals["prefixes"] += 1
                result = query(base, own, 0, f, h[:k])
                if query(base, private_setup(a, 1), 1, t, line[:k]) != result:
                    raise ValueError("different private decision on rotation")
                (old, shield, reserve), _, _, trial = result
                totals["cold_cover"] += int(old != shield)
                totals["cold_reserve"] += int(old != reserve)
                totals["cold_veto"] += int(trial is not None and trial.rank == 10)
        mem.push(e)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = challenge191.load()[1].player
    results = Counter()
    for b, f, h in human(args.folder):
        results.update(counts(base, b, f, h))
    print(json.dumps(results, sort_keys=True))
