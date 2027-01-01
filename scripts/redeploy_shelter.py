"""Try the standalone correction against the original 140 on both seats."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import interpose
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import handoff_trial
from scripts import reexposure_games as games
from scripts import reexposure_strict as strict
from scripts.replan_eval import summary


def possible(change, own, first, h):
    mem = Memory(own, 0, first)
    for e in h:
        m = tuple(e[1:3])
        if not e[0] and interpose.exposed(mem.board, m) and change(mem.decision(), m):
            return True
        mem.push(e)
    return False


def run(g, *, policy=interpose.Shelter):
    out = strict.run((g, None), policy=policy, scan=possible)
    out.update(base=g["score"])
    if "edits" not in out:
        out.update(score=g["score"])
        return out
    t, m, _ = out["edits"][0]
    h = g["events"]
    v = reconstruct(private_setup(g["board"], 0), 0, g["first"], h[:t])
    intruders = interpose.intruders(Guard(v, Evidence(v.history)), m)
    response = h[t + 1] if t + 1 < len(h) else None
    hit = (
        response[3]
        if response and response[1] in intruders and response[2] == m[1]
        else None
    )
    return dict(out, rank=v.board[m[0]], hit=hit)


def report(rows):
    changed = [r for r in rows if r.get("edits")]
    print(
        "roles",
        len(rows),
        "changed",
        len(changed),
        "edits",
        sum(len(r["edits"]) for r in changed),
        "immediate",
        Counter(r["hit"] for r in changed),
    )
    print("ranks", Counter(r["rank"] for r in changed))
    print(
        "scores",
        Counter(r["score"] for r in rows),
        summary([r["score"] for r in rows], [r["base"] for r in rows], 8),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--linked", action="store_true")
    a = p.parse_args()
    runner = partial(run, policy=interpose.LinkedOnly) if a.linked else run
    games.write(a.output, a.workers, runner, handoff_trial.source(a.paths))
    with a.output.open() as f:
        report(list(map(json.loads, f)))
