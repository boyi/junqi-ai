"""Fix the public prefix, resample compatible defenders, recheck all durations."""

import argparse
from collections import Counter

import torch

from junqi.envs.game import reconstruct
from junqi.models.choice_belief import distribution
from junqi.models.reserve import HORIZONS
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from scripts import reserve_arena as arena
from scripts.reserve_study import STUDIES, pack


@torch.no_grad()
def trial(item, first, count):
    entry, k = pack(item, first)
    t = entry["at"]
    prefix = entry["games"][0]["moves"][:t]
    v = reconstruct([0] * 30 + entry["own"], 0, first, prefix)
    ev = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(ev, [[1.0] * 12 for _ in range(25)])
    layout = distribution(arena.player.belief, v.history)
    armies = complete(v, sampler, layout.tolist(), count=count, seed=12406)
    if len(set(map(tuple, armies))) != count or item[2] in armies:
        raise ValueError("duplicate defender")
    group = [(n, None, b) for n, b in enumerate(armies)]
    modes = (*HORIZONS, "learned")
    a, b = [arena.play(group, side, modes, prefix=prefix) for side in (0, 1)]
    scores = Counter()
    for i, ((r, d), (s, e)) in enumerate(zip(a, b, strict=True)):
        arena.verify(r, s)
        index = i % len(modes)
        chosen = k if modes[index] == "learned" else index
        if (
            d != e
            or d != [t, HORIZONS[chosen]]
            or r["events"][t][:3] != entry["games"][chosen]["moves"][t][:3]
        ):
            raise ValueError("hidden information changed choice")
        if modes[index] == "learned" and r["events"] != a[i - index + k][0]["events"]:
            raise ValueError("duration path changed")
        scores[modes[index]] += arena.points(r)
    return [scores[m] for m in modes]


def run(count):
    arena.setup()
    items = [item for block in arena.blocks("test", 160, 12403) for item in block]
    for n, first, *_ in STUDIES:
        print(n, first, count, trial(items[n], first, count), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=64)
    run(**vars(p.parse_args()))
