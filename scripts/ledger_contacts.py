"""Calibration of direct officer attacks, with only group totals leaving the server."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory
from junqi.models.engagement import posterior
from junqi.search import ledger, paired_reserve, reconsider
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import Guard
from scripts.aftermath_rows import masked
from scripts.column_games import source
from scripts.paired_reserve_replies import volunteered


def groups(v, m, e, g):
    i, j = m
    origin = e.at[j]
    rs = g.known[j]
    crash = {r for r in rs if combat(v.board[i], r) == 2}
    moved = e.steps[origin] > 0
    last = v.history[-1]
    if moved != v.moved[j]:
        raise ValueError("incorrect public track")
    kinds = [
        "all",
        "moved" if moved else "stationary",
        "recent" if last[2] == j and last[3] == 1 else "other",
        "killed" if e.kills[origin] else "no_kill",
        "rear" if j < 10 else "outside",
        "marshal" if v.board[i] == 9 else "below",
        "certain" if crash == rs else "uncertain" if crash else "impossible",
        "urgent" if g.forced or g.danger or g.probes else "normal",
    ]
    return kinds, crash


@torch.no_grad()
def risks(base, v, m):
    ledger.check(v)
    i, j = m
    if m not in v.actions or not 5 <= v.board[i] <= 9 or v.board[j] != -13:
        raise ValueError("expected an attack against an unknown rank")
    e = Evidence(v.history, stable_sampling=True)
    g = Guard(v, e)
    keys, crash = groups(v, m, e, g)
    t = e.at[j]

    def probability(weights):
        w = weights[ORIGINS.index(t)].tolist()
        return sum(w[r - 1] for r in crash) / max(
            1e-12, sum(w[r - 1] for r in g.known[j])
        )

    actor = base.actor
    prior = actor.search.distribution(e, v.history)
    pred = posterior(actor.search, v, e, prior)
    values = [len(crash) / len(g.known[j]), probability(prior), probability(pred)]
    for n, seed in ((ledger.COUNT, ledger.SEED), (64, 16203)):
        boards = paired_reserve.sample(actor, base.base.nets, v, count=n, seed=seed)
        if len(boards) != n or any(-b[t] not in g.known[j] for b in boards):
            raise ValueError("invalid rank sample")
        values.append(sum(-b[t] in crash for b in boards) / n)
    return keys, values


def attacks(base, own, f, h):
    a, b = Memory(own, 0, f), Memory(own[::-1], 1, f ^ 1)
    offered = False
    for t, event in enumerate(h):
        p, i, j = event[:3]
        if (
            not p
            and t >= 8
            and a.quiet < 60
            and 5 <= a.board[i] <= 9
            and a.board[j] == -13
        ):
            v = a.decision()
            if b.decision() != v:
                raise ValueError("seat mismatch")
            keys, ps = risks(base, v, (i, j))
            if ps[2] >= reconsider.LIMIT:
                keys.append("high")
            if reconsider.propose(base.actor, v, (i, j)):
                keys.append("alternative")
                if not offered:
                    keys.append("first_alternative")
                    offered = True
            yield keys, ps, int(event[3] == 2)
        a.push(event)
        b.push(reverse(event))


def ordering(rows):
    """Pairwise discrimination. Give tied ranks half a hit."""
    x = np.asarray(rows, dtype=float)
    failed = x[x[:, 0] == 1, 1:]
    other = x[x[:, 0] == 0, 1:]
    if not len(failed) or not len(other):
        return None
    d = failed[:, None, :] - other[None, :, :]
    return ((d > 0) + 0.5 * (d == 0)).mean((0, 1)).round(5).tolist()


def run(archive, machine):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    games = (
        (masked(g) for g in source([archive], True, (machine,)))
        if machine
        else volunteered(archive, scored=True)
    )
    summary = defaultdict(list)
    count = 0
    for own, f, h, _ in games:
        count += 1
        for names, ps, y in attacks(base, own, f, h):
            for k in names:
                summary[k].append([y, *ps])
    print("games", count, "actual, uniform, prior, engagement, draw16, draw64")
    for k, rows in sorted(summary.items()):
        if k in ("all", "uncertain"):
            print("ordering", k, ordering(rows))
        x = np.array(rows)
        print(
            k,
            len(rows),
            x.sum(0).round(4).tolist(),
            ((x[:, :1] - x[:, 1:]) ** 2).mean(0).round(5).tolist(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--machine", choices=("160", "161", "162"))
    run(**vars(p.parse_args()))
