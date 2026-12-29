"""Post-hoc 083F. Preserve an attack on a confirmed flag when staging an engineer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from junqi._engine import moves

from junqi.search.access import offers
from junqi.search.guard import after
from junqi.search.timing import TimingSearch
from junqi.training.storage import append
from scripts import timing_trial
from scripts.deadline_pairs import inputs


def delays(board, known, old, stage):
    """An attack next turn is valuable even if the opponent can try to stop it."""
    flags = {j for j, ranks in known.items() if ranks == {12}}
    if not flags:
        return False

    def attack(m):
        return any(j in flags for _, j in moves(after(list(board), *m), 0))

    return attack(old) and not attack(stage)


class FlagTimingSearch(TimingSearch):
    def evaluate(self, v, old, prior, prepared=None):
        if prepared is None:
            prepared = offers(v, old)
        if prepared is None:
            return None
        plan = super().evaluate(v, old, prior, prepared)
        if (
            plan
            and plan.selected
            and delays(v.board, prepared[1].known, old, plan.selected)
        ):
            return replace(plan, selected=None)
        return plan


def setup(root):
    timing_trial.setup(root)
    _, actor = timing_trial.actors
    actor.search = FlagTimingSearch(timing_trial.checkpoint(root))


def run(root, source, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for n, row in enumerate(pool.map(timing_trial.group, inputs(source)), 1):
            append(output, [row])
            if n % 16 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
