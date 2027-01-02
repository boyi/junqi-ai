"""Extract masked features before labeling a probe from the machine referee."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.models import flag_cover
from junqi.models import headquarters as hq
from junqi.search.guard import entrances
from scripts import lineup_fit, save_trial
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged

TRAIN = lineup_fit.TRAIN
HOLD = (*lineup_fit.PAST, "177", "178", "179", "180", "181")


def probe(g):
    # The public combat outcome of the probe is deliberately excluded.
    first = g["first"]
    mem = Memory(private_setup(g["board"], 0), 0, first)
    for t, e in enumerate(g["events"]):
        s, a, b = e[:3]
        if not s and b in hq.HQ:
            v = mem.decision()
            if any(v.board[i] != -13 for i in hq.HQ):
                return
            yield t, v, (a, b)
            return
        mem.push(e)


def swap(b):
    other = list(b)
    other[1], other[3] = other[3], other[1]
    return other


def extract(g):
    for t, v, (a, b) in probe(g):
        x = hq.inputs(games.ev.web.player.actor.search, v)
        rings, z = flag_cover.features(v)
        # The same legal prefix must produce identical inputs in both seats
        # after swapping just the flag and the immobile decoy.
        list(unchanged(v, swap(g["board"]), g["first"], g["events"][:t]))
        # Labels for training and scorekeeping only.
        flag = g["board"].index(-12)
        ring = all(g["board"][i] == -11 for i in entrances(flag))
        if ring and not rings[hq.HQ.index(flag)]:
            raise ValueError("real ring marked impossible")
        return {
            "key": [g["group"], g["game"], g["side"]],
            "ply": t,
            "target": b,
            "rank": v.board[a],
            "x": x,
            "flag": flag,
            "ring": ring,
            "rings": rings,
            "z": z,
        }


def rows(source):
    for g in source:
        result = extract(g)
        if result:
            yield result


def archive(paths):
    for name, path in zip((*TRAIN, *HOLD), paths, strict=True):
        for g in save_trial.archive([path]):
            if g["group"] != name:
                raise ValueError("wrong cohort")
            yield g


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    games.ev.web.setup()
    with args.output.open("x") as dest:
        for item in rows(archive(args.paths)):
            print(json.dumps(item, separators=(",", ":")), file=dest, flush=True)
