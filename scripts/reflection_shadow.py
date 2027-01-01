"""Aggregate opening decisions locally on volunteered records. No game exports."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import private_setup, reconstruct
from junqi.search import opening_vote as vote
from scripts import reflection_games as trial
from scripts.reexposure_audit import human


@torch.no_grad()
def opening(base, own, first, h, actual):
    if len(h) != first or any(not e[0] for e in h):
        raise ValueError("expected only the opponent's first public event")
    v = reconstruct(own, 0, first, h)
    m, p = base.step(own, 0, first, h)
    q, reason = vote.inspect(base, v, m, p)
    if actual not in v.actions:
        raise ValueError("invalid recorded move")
    gains = vote.forecast(base, v, (q.leader, q.revision)) if q else None
    trial.verify(base, v, h, m, p, q, gains)
    choices = {"leader": m, "revision": m, "paired": m}
    if q:
        choices.update(
            leader=q.leader,
            revision=q.revision,
            paired=q.revision if vote.prefer(gains) else q.leader,
        )
    out = Counter(games=1, base_match=int(m == actual))
    out[reason] += 1
    for key, t in choices.items():
        out[key + "_match"] += int(t == actual)
        out[key + "_changes"] += int(t != m)
    return out


def tally(base, rows):
    out = Counter()
    for b, f, h in rows:
        for s, name in enumerate(("computer", "human")):
            board, t, events = trial.games.orient(b, f, h, s)
            if len(events) <= t or events[t][0]:
                raise ValueError("missing opening")
            x = opening(
                base, private_setup(board, 0), t, events[:t], tuple(events[t][1:3])
            )
            out.update({name + "_" + k: v for k, v in x.items()})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    trial.games.ev.web.player = base
    print(json.dumps(tally(base, human(a.folder)), sort_keys=True))
