"""Measure opportunity on consented 114 games. Never infer an unplayed result."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory
from junqi.search import outlast, settle
from scripts import paired_reserve_replies as records


def screen(own, first, events, actor, gate):
    """Condition on the observed public history, including 114's previous moves."""
    m = Memory(own, 0, first)
    opposite = Memory(own[::-1], 1, 1 - first)
    seen = Counter()
    for e in events:
        if not e[0]:
            seen["turns"] += 1
            if outlast.mobile(m.board, 0) == 2:
                seen["two"] += 1
                v = m.decision()
                if v != opposite.decision():
                    raise ValueError("seat changed observation")
                old = tuple(e[1:3])
                if old not in v.actions:
                    raise ValueError("illegal recorded move")
                if outlast.eligible(m.board, m.quiet, old):
                    seen["quiet"] += 1
                    if not seen["offered"] and (q := outlast.propose(actor, v, old)):
                        seen["offered"] = 1
                        seen["selected"] = int(gate(actor, v, q))
        m.push(e)
        opposite.push(reverse(e))
    return seen


@torch.no_grad()
def run(folder, volunteers):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    gate = settle.Confirmed(base.base.nets, settle.value.restore(folder / "3.pt"))
    total, games, scores = Counter(), Counter(), Counter()
    for own, f, h, y in records.volunteered(volunteers, scored=True):
        seen = screen(own, f, h, base.actor, gate)
        total.update(seen)
        games.update(k for k, n in seen.items() if n)
        scores[y] += 1
    print("games, turns, stages", sum(scores.values()), dict(total), dict(games))
    print("observed 114 only", [scores[k] for k in (1, 0.5, 0)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("volunteers", type=Path)
    run(**vars(p.parse_args()))
