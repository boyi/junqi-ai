"""Measure opportunity on consented 114 games. Never infer an unplayed result."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory
from junqi.search import decline_trade as trade
from junqi.search.endgame import mobile
from scripts import paired_reserve_replies as records


def screen(own, first, events, actor):
    """Use the original side's known army, public events and proposed action."""
    a = Memory(own, 0, first)
    b = Memory(own[::-1], 1, 1 - first)
    seen = Counter()
    for e in events:
        if e[0] == 0:
            seen["turns"] += 1
            old = i, j = tuple(e[1:3])
            if a.board[j] == -13 and a.board[i] < 10 and 2 <= mobile(a.board, 0) <= 6:
                seen["attacks"] += 1
                v = a.decision()
                if v != b.decision():
                    raise ValueError("seat changed observation")
                ranks = trade.active.p.Defence(v).guard.known[j]
                if trade.uncertain(v.board[i], ranks):
                    seen["at_most_trade"] += 1
                    seen["lost"] += int(e[3] == 2)
                    if trade.propose(actor, v, old):
                        seen["alternative"] += 1
        a.push(e)
        b.push(reverse(e))
    return seen


@torch.no_grad()
def run(volunteers):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    total, games, scores = Counter(), Counter(), Counter()
    for own, f, h, y in records.volunteered(volunteers, scored=True):
        seen = screen(own, f, h, base.actor)
        total.update(seen)
        games.update(k for k, n in seen.items() if n)
        scores[y] += 1
    print("games, turns, stages", sum(scores.values()), dict(total), dict(games))
    print("observed 114 only", [scores[k] for k in (1, 0.5, 0)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("volunteers", type=Path)
    run(**vars(p.parse_args()))
