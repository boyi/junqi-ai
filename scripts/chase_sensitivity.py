"""Sensitivity of the forecast on fixed human prefixes to posterior draws only."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.search import chase_intent as intent
from junqi.search import pursuit_trap
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts.reexposure_audit import audit, human

SEEDS = range(16501, 16517)


def vary(base, v, m, *, quorum=1):
    g = Guard(v, Evidence(v.history))
    forcing = pursuit_trap.traps(g, m)
    rows = Counter()
    for seed in SEEDS:
        count = intent.votes(base, v, m, forcing, seed=seed)
        matches = intent.agreements(
            base, v, stop=intent.REQUIRED, seed=seed, quorum=quorum
        )
        rows.update(
            trials=1,
            support=count,
            positive=int(count > 0),
            half=int(2 * count >= intent.DRAWS),
            fallback=int(matches < intent.REQUIRED),
            unsupported=int(matches >= intent.REQUIRED and not count),
        )
    return rows


@torch.no_grad()
def sensitivity(base, items, *, quorum=1):
    total = Counter()
    before = Counter()
    for b, f, h in items:
        mem = Memory(private_setup(b, 0), 0, f)
        hits = {t for t, _, _, flag in audit(b, f, h) if flag}
        for t, e in enumerate(h):
            if not e[0] and not e[3] and t + 1 < len(h):
                m = tuple(e[1:3])
                v = mem.decision()
                if pursuit_trap.prevent(base.actor, v, m):
                    result = vary(base, v, m, quorum=quorum)
                    total.update(result)
                    if t + 2 in hits:
                        before.update(result)
            mem.push(e)
    return {"all": total, "before": before}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--quorum", type=int, choices=(1, 2), default=1)
    opts = p.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            sensitivity(
                challenge140.load()[1].player, human(opts.folder), quorum=opts.quorum
            )
        )
    )
