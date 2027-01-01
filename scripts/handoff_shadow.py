"""Consented archive on the host only. Count opportunities, never export positions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import BASES, Memory, private_setup
from junqi.search import advance140, handoff
from scripts import reexposure_match as match
from scripts.reexposure_audit import human


@torch.no_grad()
def tally(base, records):
    stats = Counter()
    for b, f, h in records:
        stats["games"] += 1
        own = private_setup(b, 0)
        mem = Memory(own, 0, f)
        for t, e in enumerate(h):
            if not e[0]:
                stats["decisions"] += 1
                v = mem.decision()
                actual = tuple(e[1:3])
                x, j = actual
                if v.board[x] == 10 and j not in BASES and v.board[j] == -13:
                    stats["attacks"] += 1
                    stats["direct"] += bool(handoff.shots(v.board, v.actions, j))
                    if handoff.lanes(v, actual):
                        stats["lanes"] += 1
                        stats["lane_moved"] += v.moved[j]
                        stats["lane_home"] += j >= 30
                    stats["archived_offer"] += bool(handoff.offer(v, actual))
                if any(
                    handoff.eligible(v.board, v.moved, m) and handoff.lanes(v, m)
                    for m in v.actions
                ):
                    stats["possible"] += 1
                    prefix = h[:t]
                    m, state = base.step(own, 0, f, prefix)
                    q = handoff.offer(v, m)
                    stats["picked_lane"] += bool(handoff.lanes(v, m))
                    stats["picked_eligible"] += handoff.eligible(v.board, v.moved, m)
                    stats["same_possible"] += m == actual
                    if q and state == advance140.State():
                        stats["offers"] += 1
                        stats["same"] += actual == m
                        views = list(match.test_views(v, f, prefix))
                        match.verify_choice(
                            handoff.Player(base),
                            views,
                            None,
                            (q.move, handoff.State(decided=True)),
                        )
            mem.push(e)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    match.ev.web.player = base
    print(json.dumps(tally(base, human(args.folder)), sort_keys=True))
