"""Score every recorded senior attack before joining adjudicated reply labels."""

import argparse
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.search import riposte
from scripts import handoff_trial, riposte_audit
from scripts import reexposure_games as games


@torch.no_grad()
def run(g):
    env = Game(g["board"], g["first"])
    h = g["events"]
    k = 0
    out = []
    for t, v, m in riposte_audit.attacks(g):
        x, guard = riposte.features(games.ev.web.player.actor.search, v, m)
        small, camps = riposte.alternatives(v, m)
        urgent = bool(guard.probes or guard.danger or guard.forced)
        while k < t:
            if env.step(tuple(h[k][1:3])) != h[k]:
                raise ValueError("wrong event")
            k += 1
        y = riposte_audit.labels(env.get_global_state()[0], h, t)
        if y["same"] and not x["same_n"] or y["won"] and y["other"] and not x["away_n"]:
            raise ValueError("missed a legal response")
        out.append(
            {
                "t": t,
                "move": m,
                "x": x,
                "y": y,
                "urgent": urgent,
                "small": small,
                "camps": camps,
            }
        )
    return {"key": [g["group"], g["game"], g["side"]], "rows": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, run, handoff_trial.source(a.paths))
