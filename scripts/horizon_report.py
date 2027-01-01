"""Pair complete game scores. Never use a sampled terminal result as a match label."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import outlast, settle
from scripts import horizon_archive as archive
from scripts import horizon_eval as ev
from scripts import horizon_games as groups
from scripts.replan_eval import summary

read = groups.games.report.read


def validate(r, z, seed):
    if z["seed"] != seed or any(r[k] != z[k] for k in ("group", "game", "at", "offer")):
        raise ValueError("different forecast")
    margin = settle.value.MARGIN
    why, short, extended = z["reason"], z["short"], z["extended"]
    hits = z["hits"]
    urgent = hits * 2 >= settle.paired.COUNT
    if any(
        not math.isfinite(x) or abs(x) > 1.000001
        for x in (short, extended)
        if x is not None
    ):
        raise ValueError("invalid gain")
    if not 0 <= hits <= settle.paired.COUNT:
        raise ValueError("wrong contacts")
    if why == "race":
        valid = hits == 0 and short is None and extended is None
    elif why == "contact":
        valid = urgent and short is None and extended is not None
    elif why == "retain":
        valid = (
            not urgent and short is not None and short <= margin and extended is None
        )
    elif why == "extend":
        valid = (
            not urgent and short is not None and short > margin and extended is not None
        )
    else:
        raise ValueError("unknown decision")
    previous = why == "extend" or (
        why == "contact" and extended is not None and extended > margin
    )
    accepted = extended is not None and extended > margin
    if not valid or z["previous"] != previous or z["accept"] != accepted:
        raise ValueError("inconsistent verdict")
    depths = z["depths"]
    if len(depths) != (settle.paired.COUNT if why == "extend" else 0) or any(
        d not in range(2, settle.LIMIT + 1, 2) for d in depths
    ):
        raise ValueError("invalid horizon")


@torch.no_grad()
def direct(g, r, models):
    t = r["at"]
    own = private_setup(g["board"], 0)
    h = g["events"][:t]
    v = reconstruct(own, 0, g["first"], h)
    u = reconstruct(own[::-1], 1, 1 - g["first"], list(map(reverse, h)))
    if v != u:
        raise ValueError("seat changed afterstate input")
    a = r["offer"]
    q = outlast.Rescue(tuple(a["old"]), tuple(a["move"]), a["choices"], a["extra"])
    return settle.direct(models, v, q)


def selections(z, initial):
    return {
        "151": z["previous"],
        "adaptive": z["accept"],
        "direct_check": settle.confirmed(z["reason"], z["previous"], initial),
        "both": settle.confirmed(z["reason"], z["accept"], initial),
    }


def score(part, source, forecasts, folder, verified=None):
    torch.set_num_threads(1)
    print("layouts", groups.layouts())
    models = settle.value.restore(folder / "3.pt")
    decisions = iter(read(forecasts))
    checked = iter(read(verified)) if verified else None
    base = []
    scores = {k: [] for k in ("151", "adaptive", "direct_check", "both")}
    reasons = Counter()
    depths = Counter()
    changes = Counter()
    cost = []
    for g, r in archive.validate(part, ev.rows(source)):
        base.append(r["base"])
        use = {}
        if "at" in r:
            z = next(decisions, None)
            if z is None:
                raise ValueError("missing forecast")
            validate(r, z, settle.search.SEED)
            x = direct(g, r, models)
            use = selections(z, x)
            reasons[z["reason"]] += 1
            depths.update(z["depths"])
            cost.append(z["ms"])
            if r["base"] != r["score"]:
                print(
                    g["group"],
                    g["game"],
                    r["base"],
                    r["score"],
                    z["reason"],
                    round(x, 4),
                    [k for k, v in use.items() if v],
                )
        for k, s in scores.items():
            pick = use.get(k, False)
            changes[k] += int(pick)
            s.append(r["score" if pick else "base"])
        if checked is not None:
            row = next(checked, None)
            if row != [
                g["group"],
                g["game"],
                r.get("at"),
                use.get("both", False),
                scores["both"][-1],
            ]:
                raise ValueError("different verified game")
    if (
        not cost
        or next(decisions, None) is not None
        or (checked is not None and next(checked, None) is not None)
    ):
        raise ValueError("incomplete comparison")
    print(part, len(base), groups.prev.record(np.asarray(base)), dict(reasons))
    print("depths", dict(depths), "audit ms", np.quantile(cost, [0.5, 0.95]))
    for k, vals in scores.items():
        print(
            k, changes[k], groups.prev.record(np.asarray(vals)), summary(vals, base, 4)
        )
    print("both vs 151", summary(scores["both"], scores["151"], 4))


def repeat(source, folder, forecasts):
    models = settle.value.restore(folder / "3.pt")
    records = {(g["group"], g["game"]): (g, r) for g, r in ev.rows(source) if "at" in r}
    seeds = ev.outcome_seeds.SEEDS
    stream = iter(read(forecasts))
    seen = set()
    for z in stream:
        k = z["group"], z["game"]
        if k in seen:
            raise ValueError("repeated game")
        seen.add(k)
        g, r = records[k]
        x = direct(g, r, models)
        uses = []
        for seed in seeds:
            if seed != seeds.start:
                z = next(stream, None)
            if not z:
                raise ValueError("missing seed")
            validate(r, z, seed)
            uses.append(selections(z, x))
        print(
            k,
            r["base"],
            r["score"],
            round(x, 4),
            {a: sum(u[a] for u in uses) for a in uses[0]},
        )
    if not seen:
        raise ValueError("empty repeat")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("history", "fresh", "repeat"))
    for k in ("source", "forecasts", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--verified", type=Path)
    a = p.parse_args()
    if a.part == "repeat":
        repeat(a.source, a.folder, a.forecasts)
    else:
        score(**vars(a))
