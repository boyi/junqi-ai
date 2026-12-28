"""Offline diagnostic. Offer the same-target engineer before revealing the result."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, rotate
from junqi.models.policy import load_actor
from junqi.search.advantage import CHECK, PROPOSAL, RAID, features, score
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.joint import LAYOUTS, SHIELD, feasible
from junqi.search.minefield import blend
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.distill_replay import opportunities
from scripts.safe_replay import alternate

PROTECTED = tuple(SHIELD.nonzero().flatten().tolist())


def evaluate(actor, v, ev, pred, dist, pair):
    coef, margin = actor.search.advantage
    estimates = []
    for tag in (PROPOSAL, CHECK):
        x = features(actor, v, ev, pred, dist, pair, tag)
        if x is None:
            return None
        estimates.append({"gain": score(coef, x), "raid": x[RAID]})
    return {
        "estimates": estimates,
        "choose": all(x["gain"] > margin and x["raid"] <= 0 for x in estimates),
    }


@torch.no_grad()
def probe(actor, base, v, current):
    """Only a recorded public move and that player's view enter this test."""
    if base.search.advantage or base.search.joint is not None or base.search.field:
        raise ValueError("expected the extended reference before reranking")
    options = dict(opportunities(v, current)).get("engineer")
    if not options:
        raise ValueError("expected a direct engineer alternative")
    direct = min(options)
    pair = current, direct
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    domains = tuple(frozenset(ev.options[t]) for t in ORIGINS)
    local = tuple(
        k
        for k in PROTECTED
        if 12 in domains[LAYOUTS[k][0]]
        and all(11 in domains[i] for i in LAYOUTS[k][1:])
    )
    result = {
        "direct": direct,
        "protected": len(feasible(domains, local)),
        "network": None,
        "uniform": None,
    }
    if guard.forced or guard.danger or v.quiet >= 24 or current[1] in BASES:
        return result
    proof = Defence(v, guard)
    if (
        not set(pair) <= choices(v, guard=guard)
        or proof.check(pair, 3, False)
        or proof.alternatives(direct)
    ):
        return result
    dist = probabilities(base, v)
    raw = base.search.distribution(ev, v.history).tolist()
    # Give each compatible flag-and-mine layout equal weight. Preserve the
    # network's conditional proportions of mobile ranks at each square.
    flat = blend(ev, raw, (1, 1, 1, 1), 1)
    for name, pred in (("network", raw), ("uniform", flat)):
        result[name] = evaluate(actor, v, ev, pred, dist, pair)
    return result


def inspect(actor, base, rec, row):
    t = row["ply"] - 1
    event = rec["events"][t]
    current = rotate(event[1:3], event[0])
    if list(current) != row["old"] or rec["game"] != row["game"]:
        raise ValueError("replay does not match the original move")
    v = decision(rec, t)
    result = probe(actor, base, v, current)
    seen = set()
    for b, other in alternate(v, Random(55411 + t)):
        if v != other or result != probe(actor, base, other, current):
            raise ValueError("engineer evaluation depends on a hidden rank")
        seen.add(tuple(b))
        if len(seen) == 2:
            break
    if len(seen) < 2 or list(result["direct"]) != row["direct"]:
        raise ValueError("unverified counterfactual")
    # Join scores only after all public decisions and both invariant checks.
    return {
        **{k: row[k] for k in ("folder", "file", "game", "ply")},
        **result,
        "mine": row["rank"] == 11,
        "delta": row["scores"][2] - row["scores"][0],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "base", "replay", "root"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    actor, base = map(load_actor, (args.model, args.base))
    for row in records(args.replay):
        if row["kind"] != "engineer":
            continue
        path = args.root / row["folder"] / row["file"]
        rec = next(r for r in records(path) if r["game"] == row["game"])
        print(json.dumps(inspect(actor, base, rec, row)), flush=True)
