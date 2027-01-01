"""Aggregate only. Inspect the original comparator at actual 114 public prefixes."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory
from junqi.search import advantage
from scripts import paired_reserve_replies as records
from scripts import rank_mine


def assess(actor, v):
    data = rank_mine.context(actor, v)
    if not data:
        return
    e, p, g, dist = data
    pair = advantage.shortlist(v, g, dist)
    if not pair or (actor.search.keep_capture and advantage.skips_capture(v, g, pair)):
        return
    w, threshold = actor.search.advantage
    flags = []
    for tag in (advantage.PROPOSAL, advantage.CHECK):
        d = advantage.features(actor, v, e, p, dist, pair, tag)
        if d is None or d[advantage.RAID] > 0 or advantage.score(w, d) <= threshold:
            return
        material = advantage.score(w[12:15], d[12:15])
        similar = d[8] > 0 and max(d[12:15]) < 0 and material > 0
        flags.append(
            (
                similar,
                similar and advantage.score(w, d) - material - w[8] * d[8] <= threshold,
            )
        )
    return pair[1], all(s for s, _ in flags), any(a for _, a in flags)


def inspect(actor, own, first, h):
    a, b = Memory(own, 0, first), Memory(own[::-1], 1, 1 - first)
    stats = Counter()
    for e in h:
        if not e[0]:
            v = a.decision()
            if v != b.decision():
                raise ValueError("inconsistent observation")
            stats["turns"] += 1
            result = assess(actor, v)
            if result:
                move, similar, sensitive = result
                stats["swaps"] += 1
                stats["both_batches"] += int(similar)
                stats["both_sensitive_at_least_once"] += int(similar and sensitive)
                if similar and sensitive and move == tuple(e[1:3]):
                    stats["played"] += 1
                    stats["attacker_lost"] += int(e[3] == 2)
        a.push(e)
        b.push(reverse(e))
    return stats


@torch.no_grad()
def run(folder):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    totals = Counter()
    outcomes = Counter()
    for own, f, h, y in records.volunteered(folder, scored=True):
        totals.update(inspect(base.actor, own, f, h))
        outcomes[y] += 1
    print("observed 114", [outcomes[y] for y in (1, 0.5, 0)])
    print("original ranker in isolation", dict(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(**vars(p.parse_args()))
