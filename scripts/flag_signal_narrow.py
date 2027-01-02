"""After-action hypothesis. Only add a probe when two models favor this target."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from junqi.models import flag_cover
from junqi.models import headquarters as hq
from scripts import flag_signal_guard as guard
from scripts import mine_guard_rival, save_trial
from scripts.branch_audit import unchanged
from scripts.flag_location_rows import games, swap
from scripts.flag_signal_rows import opportunity
from scripts.flag_signal_trial import Player


@torch.no_grad()
def probe(actor, models, v, old):
    if old[1] in hq.HQ:
        return None
    model, cover = models
    plan = guard.proposal(actor, model, v, old)
    if not plan or not plan["accepted"]:
        return None
    target = plan["new"][1]
    if target not in hq.HQ:
        return None
    prior = flag_cover.probability(
        cover, hq.inputs(actor.search, v), *flag_cover.features(v)
    )
    probs = [plan["p"], prior]
    if target == 3:
        probs = [1 - p for p in probs]
    if min(probs) > 0.5:
        return dict(plan, estimates=probs)


def candidates(source, models):
    n = hits = 0
    for g in source:
        n += 1
        item = opportunity(g)
        if item is not None:
            hits += 1
            if probe(games.ev.web.player.actor, models, *item):
                v, _ = item
                prefix = g["events"][: len(v.history)]
                for army in (g["board"], swap(g["board"])):
                    list(unchanged(v, army, g["first"], prefix))
                yield g
    print("records, opportunities", n, hits, flush=True)


def replay(g, *, models, swapped=False):
    # Screened on the old reference only. Replay 184 from the opening,
    # allowing it to reach a different position or no opportunity at all.
    b, f = g["board"], g["first"]
    if swapped:
        # Matched stress test from the opening. Never force the original history.
        b = swap(b)
    rival = g["key"][0] == "earlier" or g["group"] == "182"
    other = mine_guard_rival.Rival() if rival else games.ev.web.player
    h, y, *_ = games.verified(b, f, lambda: (save_trial.incumbent(), other))
    line, z, players, opposite = games.verified(
        b, f, lambda: (Player(save_trial.incumbent(), models, probe), other)
    )
    change = players[0].change
    if change != opposite[0].change:
        raise ValueError("rotation changed intervention")
    row = {
        "key": g["key"],
        "base": y,
        "score": z,
        "original": len(h),
        "length": len(line),
    }
    if swapped:
        row["swapped"] = True
    if not change:
        if h != line:
            raise ValueError("unexpected change")
        return row
    t, old, new = change
    if line[:t] != h[:t] or line[t][:3] != [0, *new] or h[t][:3] != [0, *old]:
        raise ValueError("incorrect divergence")
    return dict(row, ply=t, old=old, new=new, hit=b[new[1]] == -12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("earlier", type=Path, nargs=13)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--swap",
        action="store_true",
        help="replay the same selections with only the rival HQs exchanged",
    )
    a = p.parse_args()
    games.ev.web.setup()
    models = guard.load(), json.loads(Path("configs/cover186.json").read_text())
    with a.archive.open() as src:
        jobs = list(candidates(map(json.loads, src), models))
    print("diagnostic", len(jobs), flush=True)
    source = (
        dict(g, key=["earlier", g["group"], g["game"], g["first"], 0])
        for g in mine_guard_rival.source(a.earlier)
    )
    jobs.extend(candidates(source, models))
    print("total", len(jobs), flush=True)
    games.write(
        a.output, a.workers, partial(replay, models=models, swapped=a.swap), jobs
    )
