"""Change only the opponent on every opening where delaying changed play vs 061."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from scripts import reexposure_games as games
from scripts import tempo_check, tempo_report
from scripts.redeploy_shadow import Resume


def source(paths, trials):
    with trials.open() as f:
        for g, r in zip(tempo_check.source(paths), map(json.loads, f), strict=True):
            if g["group"] not in tempo_check.match.OLD:
                raise ValueError("need 061 controls")
            if tempo_report.join(g, r):
                yield g, r


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


class Plain:
    """Greedy network response with no search, only after the recorded prefix."""

    def step(self, own, seat, first, events, pending):
        v = reconstruct(own, seat, first, events)
        p = neural_prior(games.ev.web.player.actor, v)
        return rotate(v.actions[p.index(max(p))], seat), None


def run(item, *, head, plain=False):
    g, r = item
    base = games.ev.web.player
    t = r["decisions"][0][0]
    opp = Resume(Plain(), g["events"][:t]) if plain else base
    h, score, *_ = games.verified(g["board"], g["first"], lambda: (base, opp))
    control = dict(g, events=h, score=score)
    trial = tempo_check.run(control, head=head, opponent=opp)
    x = tempo_report.join(control, trial) or h
    legacy = tempo_report.join(g, r)
    prefix = common(g["events"], h)
    same = prefix >= t
    if (plain and not same) or (
        same and (prefix == t or x[: t + 1] != legacy[: t + 1])
    ):
        raise ValueError("different decision before opponent changed")
    return {
        "group": g["group"],
        "game": g["game"],
        "t": t,
        "same": same,
        "reached": "decisions" in trial,
        "base": g["score"],
        "wait": r["score"],
        "control": score,
        "trial": trial.get("score", score),
        "common_attack": prefix,
        "common_delay": common(legacy, x),
        "identical": h == g["events"] and x == legacy,
    }


def report(rows, rival):
    for same in (True, False):
        part = [r for r in rows if r["same"] == same]
        c = Counter()
        for r in part:
            old = r["wait"] - r["base"]
            new = r["trial"] - r["control"]
            c.update(
                {
                    "061": old,
                    rival: new,
                    "changed delta": int(old != new),
                    "identical": int(r["identical"]),
                    "changed vs " + rival: int(r["reached"]),
                }
            )
        print("same prefix", same, len(part), dict(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("controls", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--plain", action="store_true")
    a = p.parse_args()
    games.write(
        a.output,
        a.workers,
        partial(run, head=tempo_check.frozen(a.model), plain=a.plain),
        source(a.controls, a.trial),
    )
    with a.output.open() as f:
        report(list(map(json.loads, f)), "network" if a.plain else "140")
