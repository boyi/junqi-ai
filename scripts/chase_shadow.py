"""Report aggregates for the consented archive. Never write individual human rows."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import private_setup, reconstruct
from junqi.search import attack_cost, exit_cost, pursuit_trap
from junqi.search import chase_intent as intent
from scripts import cost_shadow
from scripts import reexposure_match as match
from scripts.reexposure_audit import audit, human


@torch.no_grad()
def summary(base, games):
    models = {
        "base": base,
        "combined": pursuit_trap.Combined(base),
        "attack": attack_cost.Player(base),
        "hold": intent.Hold(base),
        "one": intent.Player(base),
        "half": intent.Half(base),
        "exit": exit_cost.Player(base),
        "adaptive": intent.Adaptive(base),
        "direct": intent.Direct(base),
        "majority": intent.Majority(base),
    }
    totals = Counter()
    results = {k: Counter() for k in models}
    for b, f, h in games:
        totals["games"] += 1
        own = private_setup(b, 0)
        losses = {t for t, _, _, hit in audit(b, f, h) if hit}
        for t, e in enumerate(h):
            if e[0]:
                continue
            totals["decisions"] += 1
            moves = cost_shadow.compare(list(models.values()), own, f, h[:t])
            choices = dict(zip(models, moves, strict=True))
            raw = choices["base"]
            if raw != tuple(e[1:3]):
                totals["different_history"] += 1
                continue
            if raw == choices["combined"]:
                if any(m != raw for m in moves):
                    raise ValueError("unexpected change")
                continue
            v = reconstruct(own, 0, f, h[:t])
            if not pursuit_trap.prevent(base.actor, v, raw):
                if any(
                    choices[j] != choices["attack"]
                    for j in ("hold", "one", "half", "adaptive", "direct", "majority")
                ):
                    raise ValueError("unexpected change to a direct rescue")
                continue
            totals["offers"] += 1
            n = intent.agreements(base, v)
            totals["poor_fit"] += n < intent.REQUIRED
            strict = intent.agreements(base, v, quorum=2) < intent.REQUIRED
            totals["poor_majority"] += strict
            before = t + 2 in losses
            totals["poor_majority_before_hit"] += before and strict
            totals["before_hit"] += before
            totals["poor_fit_before_hit"] += before and n < intent.REQUIRED
            for label, player in models.items():
                m = choices[label]
                flags = cost_shadow.replay(
                    player, b, f, h[:t], m, h[t + 1] if t + 1 < len(h) else None
                )
                r = results[label]
                r["changed"] += m != raw
                r.update(flags)
                if before:
                    r.update({"before_" + k: count for k, count in flags.items()})
    return {"totals": totals, "policies": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    match.ev.web.player = base
    print(json.dumps(summary(base, human(args.folder)), sort_keys=True))
