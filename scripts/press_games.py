"""Match two kinds of opponent replies at exactly the same private decision."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import tempo_cover
from scripts import handoff_trial, tempo_check, tempo_report, tempo_switch
from scripts import reexposure_games as games

GROUPS = {
    "fit": ("167", "167b", "168", "169"),
    "check": games.RECHECK,
    "test": games.PRESS,
}


def controls(paths, split):
    for tag, path in zip(GROUPS[split], paths, strict=True):
        for g in handoff_trial.source([path]):
            if g["group"] != tag:
                raise ValueError("wrong opening group")
            yield g


def paired(paths, split, trial):
    with trial.open() as f:
        for g, r in zip(controls(paths, split), map(json.loads, f), strict=True):
            if split == "fit":
                r = tempo_report.past(g, r)
            line = tempo_report.join(g, r)
            yield g, r, line


def altered(paths, split, trial):
    for g, r, line in paired(paths, split, trial):
        if line:
            yield g, r


def fork(g, r):
    t, m, a = r["decisions"][0]
    own = private_setup(g["board"], 0)
    h = g["events"][:t]
    v = reconstruct(own, 0, g["first"], h)
    return v, tuple(m), tuple(a), h


def plain(job, *, head):
    g, r = job
    v, _m, a, _h = fork(g, r)
    if tempo_cover.hazards(v, a):
        return {"group": g["group"], "game": g["game"], "side": g["side"], "skip": True}
    row = tempo_switch.run(job, head=head, plain=True)
    if not row["same"] or not row["reached"]:
        raise ValueError("not the same fork")
    return dict(row, side=g["side"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=GROUPS)
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    head = tempo_check.frozen(a.policy)
    games.write(
        a.output,
        a.workers,
        partial(plain, head=head),
        altered(a.paths, a.split, a.trial),
    )
