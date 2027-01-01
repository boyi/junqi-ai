"""Audit both-visible losses in the majority-policy games and flag blocks in game 72."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search.clean_capture import conceded
from junqi.search.rescue import Defence
from scripts import cost_stress, cost_trial
from scripts import reexposure_games as games
from scripts.cost_totals import exits
from scripts.reexposure_proof import rows


def blocks(v, move):
    defence = Defence(v)
    lost = defence.check(v.actions, 2, False)
    if move not in lost:
        return []
    # Failure to prove a two-turn loss does not prove a successful defence.
    return [a for a in v.actions if a not in lost]


def audit(path, paths):
    games.ev.web.setup()
    for g, _, _, _, _, h, y in cost_trial.read(path, paths):
        b, f = g["board"], g["first"]
        for label, t, _, hit in rows(b, f, h):
            if label != "both" or not hit:
                continue
            v = reconstruct(private_setup(b, 0), 0, f, h[:t])
            m = tuple(h[t][1:3])
            print(
                g["group"],
                g["game"],
                g["side"],
                t + 1,
                m,
                h[t + 1][1:3],
                y,
                len(h),
                dict(exits(v, m)),
            )
            if (g["group"], g["game"], g["side"], t) != ("165", 72, 1, 58):
                continue
            guard = Defence(v).guard
            for a in blocks(v, m):
                line, z = cost_stress.play(games.ev.web.player, b, f, h[:t], a)
                threats = sorted(conceded(guard, a)) if not v.board[a[1]] else None
                print("block", a, threats, z, t + len(line), line[-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    opts = p.parse_args()
    audit(opts.path, opts.paths)
