"""Count eligible opportunities on consented games, without exporting any game data."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from scripts import arbiter_screen as scan
from scripts.paired_reserve_replies import volunteered


@torch.no_grad()
def count(folder):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    # A placeholder comparator for structural availability only. Scores are
    # never read, and no invented continuation counts as a human game.
    agent = scan.policy.Player(base, [0.0] * scan.policy.advantage.WIDTH)
    totals = Counter()
    games = Counter()
    scores = Counter()
    for own, first, h, y in volunteered(folder, scored=True):
        scores[y] += 1
        current = Counter()
        current["turns"] = sum(not e[0] for e in h)
        for _, v, m in scan.positions(own, first, h):
            if scan.policy.opportunity(v, m):
                current["possible"] += 1
                current["late"] += int(scan.policy.mobile(v.board, 0) <= 6)
                q = agent.inspect(v, m)
                if q is not None:
                    current["pair"] += 1
                    current["late_pair"] += int(q.movers <= 6)
        totals.update(current)
        games.update(k for k, n in current.items() if n)
    print("actual 114 only", [scores[y] for y in (1, 0.5, 0)])
    for k in ("turns", "possible", "late", "pair", "late_pair"):
        print(k, totals[k], games[k])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    count(**vars(p.parse_args()))
