"""Secondary 084S experiment. Veto high-risk approaches without changing the fitted actor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from junqi.models.clearance_value import NAMES
from junqi.search.clearance_plan import ClearanceSearch
from junqi.training.storage import append
from scripts import clearance_trial, timing_trial
from scripts.deadline_pairs import inputs


def veto(features):
    x = dict(zip(NAMES, features, strict=True))
    if x["open"] < 0.75:
        return "interruption"
    # isolated is already weighted by P(mine), encoded above as 2P-1.
    if x["last"] and x["isolated"] >= (1 + x["mine"]) / 4:
        return "last_engineer"
    return None


class GuardedSearch(ClearanceSearch):
    def evaluate(self, v, old, prior, prepared=None):
        plan = super().evaluate(v, old, prior, prepared)
        if plan is not None and plan.selected and veto(plan.features):
            return replace(plan, selected=None)
        return plan


def setup(root):
    clearance_trial.setup(root)
    agents = clearance_trial.actors
    agents["084"].search = GuardedSearch(clearance_trial.checkpoint(root))
    timing_trial.actors = agents["061"], agents["084"]


def run(root, source, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for z in pool.map(timing_trial.group, inputs(source)):
            append(output, [z])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    run(args.root, args.source, args.output, args.workers)
