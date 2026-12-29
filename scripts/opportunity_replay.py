"""Re-run each decision under two masked layouts before labeling the true board."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from junqi._engine import opportunities

from junqi.agents.inference import neural_prior
from junqi.models.policy import load_actor
from junqi.search.blockade import replacements
from junqi.search.opportunity import eligible, gate, report
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.engineer_pairs import finish
from scripts.opportunity_pairs import DUELS
from scripts.safe_replay import invariant
from scripts.search_labels import replay_line
from scripts.teach_probe import best


def inspect(v, models):
    if not eligible(v):
        raise ValueError("unexpected change outside closing position")
    rng = Random(58014 + len(v.history))
    dist = {k: invariant(a, v, rng) for k, a in models.items()}
    chosen = {k: best(v, s) for k, s in dist.items()}
    base = chosen["control"]
    pool = replacements(v, base, "forced") or gate(v, base)
    if not set(chosen.values()) - {base} or not set(chosen.values()) <= pool | {base}:
        raise ValueError("forbidden alternative")
    info = report(
        models["select"].search, v, dist["control"], neural_prior(models["control"], v)
    )
    if not info or info["actions"][info["choice"]] != chosen["select"]:
        raise ValueError("choice inconsistent with masked estimates")
    return chosen, info


def audit(path, models, cache, *, duels=DUELS, inspector=inspect, control="control"):
    duel = path.parents[1].name
    new, old = duels[duel]
    forks = []
    rows = list(records(path))
    for e in changes(rows):
        r = rows[e["game"] - 1]
        v = decision(r, e["t"])
        key = ("info", v)
        if key not in cache:
            cache[key] = inspector(v, models)
        chosen, info = cache[key]
        moves = [chosen[old], chosen[new]]
        if moves != list(map(tuple, e["ms"])):
            raise ValueError("swap changed inference")
        b = r["initial"] if not e["p"] else [-y for y in r["initial"][::-1]]
        sim = Simulation(b, v.history)
        if sim.decision() != v:
            raise ValueError("wrong perspective")
        actual = opportunities([sim.game.get_global_state()[0]], v.quiet, moves)
        lines = []
        for m in moves:
            key = ("line", v, tuple(b), m)
            if key not in cache:
                cache[key] = finish(b, v, m, models[control], models[control])
            replay_line(b, v, m, cache[key])
            lines.append(cache[key])
        forks.append(dict(**e, chosen=chosen, info=info, actual=actual, lines=lines))
    return {"duel": duel, "family": path.parent.name, "file": path.name, "forks": forks}


def load(control, select, replace):
    torch.set_num_threads(1)
    return {
        k: load_actor(p)
        for k, p in {"control": control, "select": select, "replace": replace}.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("control", "select", "replace", "folder"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    models = load(args.control, args.select, args.replace)
    cache = {}
    for path in sorted(args.folder.glob("*/*/*.jsonl")):
        print(json.dumps(audit(path, models, cache)), flush=True)
