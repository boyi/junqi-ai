"""Same first proposal as the camp policy, different attack or original move."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import divert, front_cover
from junqi.search.handoff import State
from scripts import cost_trial, handoff_trial, riposte_report
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary


@torch.no_grad()
def run(job, *, model):
    g, r = job
    camp, item = riposte_report.compare(g, r)
    info = {k: g[k] for k in cost_trial.KEYS}
    info.update(base=g["score"], camp=camp, attack=g["score"])
    if not item:
        return info
    b, f, t = g["board"], g["first"], item["t"]
    prefix = g["events"][:t]
    v = reconstruct(private_setup(b, 0), 0, f, prefix)
    base = games.ev.web.player
    q = front_cover.offer(base, model, v, tuple(item["old"]))
    if not q or q.camp != tuple(item["new"]):
        raise ValueError("different risk trigger")
    player = divert.Player(base, model)
    action = player.change(v, q)
    match.verify_choice(
        player, match.test_views(v, f, prefix), None, (action, State(decided=True))
    )
    if action == q.attack:
        return info
    line, y, *_ = games.verified(b, f, lambda: (divert.Player(base, model), base))
    if line[:t] != prefix or tuple(line[t][1:3]) != action:
        raise ValueError("wrong intervention")
    return dict(
        info,
        attack=y,
        move=action,
        t=t,
        hit=line[t][3],
        alive2=riposte_report.stats(b, f, line, t, q.attack)["alive2"],
    )


def report(rows):
    edits = [r for r in rows if "move" in r]
    print(
        "roles",
        len(rows),
        "edits",
        len(edits),
        "contact",
        Counter(r["hit"] for r in edits),
        "alive",
        sum(r["alive2"] for r in edits),
    )
    y = [r["attack"] for r in rows]
    for mode in ("base", "camp"):
        ref = [r[mode] for r in rows]
        print(
            mode,
            "on changes",
            sum(r["attack"] - r[mode] for r in edits),
            "all",
            Counter(y),
            sum(y),
            summary(y, ref, 8),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    head = json.loads(a.model.read_text())["full"]
    with a.trials.open() as f:
        pairs = zip(handoff_trial.source(a.paths), map(json.loads, f), strict=True)
        games.write(a.output, a.workers, partial(run, model=head), pairs)
    with a.output.open() as f:
        report(list(map(json.loads, f)))
