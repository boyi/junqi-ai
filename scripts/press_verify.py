"""Verify the frozen choices under private substitutions and from the opening."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import process_time

import torch

from junqi.search import press, regroup, tempo_cover
from scripts import cost_trial, press_games, tempo_check, tempo_report
from scripts import reexposure_games as games
from scripts import reexposure_match as match


def source(paths, split, trial, features):
    with features.open() as f:
        for (g, r), x in zip(
            press_games.altered(paths, split, trial), map(json.loads, f), strict=True
        ):
            if x["key"] != [g[k] for k in cost_trial.KEYS] or r["decisions"][0] != [
                x["t"],
                x["attack"],
                x["wait"],
            ]:
                raise ValueError("wrong test prefix")
            yield g, r, x


def decision(base, risk, model, v, m, a):
    start = process_time()
    safe = not tempo_cover.hazards(v, a)
    x = press.forecast(base, risk, v, m, a) if safe else None
    elapsed = process_time() - start
    use = {
        "guard": safe,
        "policy": safe and press.delay(press.estimates(model, x)),
        "initiative": safe and not press.dominated(x),
    }
    return x, elapsed, use


@torch.no_grad()
def run(job, *, risk, model):
    g, r, ref = job
    v, m, a, h = press_games.fork(g, r)
    base = games.ev.web.player
    x, elapsed, use = decision(base, risk, model, v, m, a)
    if x != ref.get("features"):
        raise ValueError("different forecast")
    agents = {
        "guard": tempo_cover.Player(base, risk),
        "policy": press.Player(base, risk, model),
        "initiative": press.Initiative(base, risk),
    }
    views = list(match.test_views(v, g["first"], h))
    if len(views) != 2:
        raise ValueError("missing physical seat")
    for name, player in agents.items():
        watch = regroup.Watch(v, m, a) if use[name] else None
        post = regroup.State(decided=True, watch=watch)
        match.verify_choice(player, views, None, (a if use[name] else m, post))

    # Acceptance and rejection lead to exactly two possible states. The original
    # trial already played the accepted one. Check a live cancellation when present.
    name = "initiative" if use["policy"] and not use["initiative"] else "policy"
    path = tempo_report.join(g, r) if use[name] else g["events"]
    value = r["score"] if use[name] else g["score"]
    line, y, *_ = games.verified(g["board"], g["first"], lambda: (agents[name], base))
    if (line, y) != (path, value):
        raise ValueError("unexpected continuation")
    return {
        "key": ref["key"],
        "use": use,
        "seconds": elapsed,
        "replayed": name,
        "score": y,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("check", "test"))
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    weights = json.loads(a.model.read_text())
    games.write(
        a.output,
        a.workers,
        partial(run, risk=tempo_check.frozen(a.policy), model=weights),
        source(a.paths, a.split, a.trial, a.features),
    )
