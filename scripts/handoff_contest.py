"""Re-use verified first forks. Replay declined offers fully to check the fallback."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import handoff
from scripts import cost_trial, handoff_continue
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary


@torch.no_grad()
def run(job):
    g, row = job
    info = {k: g[k] for k in cost_trial.KEYS}
    _, score = cost_trial.line(g, row)
    info.update(base=g["score"], all=score, contest=score)
    if not row.get("edits"):
        return info
    t, old, new = row["edits"][0]
    b, f, h = g["board"], g["first"], g["events"][:t]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    q = handoff.offer(v, tuple(old))
    if not q or q.move != tuple(new):
        raise ValueError("different proposal")
    use = handoff.contest(v, q)
    base = games.ev.web.player

    def pair():
        return handoff.Player(base, handoff.contest), base

    match.verify_choice(
        pair()[0],
        match.test_views(v, f, h),
        None,
        (q.move if use else q.old, handoff.State(decided=True)),
    )
    if not use:
        path, y, *_ = games.verified(b, f, pair)
        if path != g["events"] or y != g["score"]:
            raise ValueError("incorrect fallback")
        info["contest"] = y
    return dict(info, use=use, ply=t + 1)


def report(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    print(len(rows), Counter(r.get("use") for r in rows))
    for r in rows:
        if r.get("use") is False:
            print("kept exchange", r)
    base = [r["base"] for r in rows]
    for name in ("all", "contest"):
        scores = [r[name] for r in rows]
        print(name, Counter(scores), sum(scores), summary(scores, base, 8))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, handoff_continue.jobs(a.paths, a.trials))
    report(a.output)
