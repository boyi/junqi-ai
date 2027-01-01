"""Check whole half-armies, including horizontal reflections, across all splits."""

from collections import defaultdict

from scripts import regroup_fresh
from scripts import return_eval as reference
from scripts import timing_report as check
from scripts.gate_positions import pairs
from scripts.relief_pairs import POOLS
from scripts.rival_rows import SPLITS


def groups():
    sets = defaultdict(set)
    for split, (seed, n) in POOLS.items():
        for group in pairs(seed, n):
            for b in group:
                sets[split].update(check.layout(b))
        if len(sets[split]) != 2 * n:
            raise ValueError("repeated fast army")
    for split, parts in SPLITS.items():
        for g in parts:
            seed, n = reference.SCHEDULE[g]
            for _, _, b, _ in regroup_fresh.schedule(check.arena.ev.POOLS, seed, n):
                sets["search-" + split].update(check.layout(b))
    check.separate(*sets.values())
    print({k: len(v) for k, v in sets.items()})


if __name__ == "__main__":
    groups()
