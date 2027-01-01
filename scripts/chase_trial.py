"""Compare 165 policies with the same 140 controls and frozen 163 interventions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from junqi.search import chase_intent as intent
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import cost_trial as trial
from scripts import reexposure_games as games

POLICIES = {
    "one": intent.Player,
    "half": intent.Half,
    "hold": intent.Hold,
    "adaptive": intent.Adaptive,
    "direct": intent.Direct,
    "majority": intent.Majority,
}


def tracked(policy, seen):
    """Observe the shared selector interface, never the underlying board."""

    class Trace(policy):
        def choose(self, v, g, old, ranked):
            selected = super().choose(v, g, old, ranked)
            key = (v, old, ranked)
            if seen.setdefault(key, selected) != selected:
                raise ValueError("inconsistent result")
            return selected

    return Trace


def agrees(player, seen):
    """Policies are identical outside choose(). Check every offer, including vetoes."""
    return all(
        player.choose(v, Guard(v, Evidence(v.history)), old, ranked) == result
        for (v, old, ranked), result in seen.items()
    )


@torch.no_grad()
def run(job, *, names=tuple(POLICIES), separate=False):
    records = {}
    for name in names:
        if name in records:
            continue
        seen = {}
        rec = trial.run(job, policy=tracked(POLICIES[name], seen))
        records[name] = rec
        if separate:
            continue
        # A first divergence would have to occur on this very path. The trace
        # includes all offers in the scan and in each physical seat simulation.
        for other in names:
            if other not in records and agrees(
                POLICIES[other](games.ev.web.player), seen
            ):
                records[other] = rec
    return records


def write(directory, paths, workers, names, separate):
    directory.mkdir()
    fn = partial(run, names=names, separate=separate)
    with ExitStack() as stack:
        out = {n: stack.enter_context((directory / n).open("x")) for n in names}
        with ProcessPoolExecutor(workers, initializer=games.ev.web.setup) as pool:
            for i, result in enumerate(pool.map(fn, trial.source(paths)), 1):
                for n, f in out.items():
                    print(
                        json.dumps(result[n], separators=(",", ":")), file=f, flush=True
                    )
                if not i % 8:
                    print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--names", choices=list(POLICIES), nargs="+", default=list(POLICIES))
    p.add_argument("--separate", action="store_true")
    write(**vars(p.parse_args()))
