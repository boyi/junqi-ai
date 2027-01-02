"""Count games, score differences and first alerts after play is complete."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.models.engagement import posterior
from junqi.search.evidence import Evidence
from junqi.search.last_contact import probability
from scripts import conditional192, once192
from scripts.fresh192 import games


def alert(r, k):
    """Label every suspect at the first alert after the game, outside the policies."""
    b, f, line = r["board"], r["first"], r["events"]
    v = reconstruct(private_setup(b, 0), 0, f, line[:k])
    old = tuple(line[k][1:3])
    d = conditional192.possible(v, old)
    if not d:
        raise ValueError("no conditional threat")
    cells = list(conditional192.attackers(d, old))
    evidence = Evidence(v.history)
    net = games.ev.web.player.actor.search
    prior = net.distribution(evidence, v.history)
    contact = posterior(net, v, evidence, prior)
    estimates = {
        x: probability(contact, evidence, d.guard.known, x, (1,)) for x in cells
    }
    # The other side's private setup is used ONLY to score the prediction.
    enemy = Memory(private_setup(b, 1), 1, f)
    for event in line[:k]:
        enemy.push(event)
    if any(enemy.board[x] not in d.guard.known[x] for x in cells):
        raise ValueError("excluded true identity")
    return {x: (enemy.board[x], estimates[x]) for x in cells}


def scores(rows):
    full = []
    hits = []
    labels = []
    for i, r, repeated, once in rows:
        line = once192.validate(i, r, repeated)
        other = once192.validate(i, r, once)
        entries = repeated["entries"]
        if len(entries) <= 1 and repeated != once:
            raise ValueError("unexplained difference")
        if len(entries) > 1:
            k = entries[1]
            if (
                once["entries"] != entries[:1]
                or line[:k] != other[:k]
                or len(other) <= k
                or line[k] == other[k]
            ):
                raise ValueError("second intervention mismatch")
        record = [r["before"], r["score"], repeated["score"], once["score"]]
        if entries:
            ranks = alert(r, entries[0])
            print(
                "game",
                i,
                "plies",
                [k + 1 for k in entries],
                "suspects",
                ranks,
                "scores",
                record,
            )
            hits.append(any(rank == 1 for rank, _ in ranks.values()))
            labels.extend((int(rank == 1), p) for rank, p in ranks.values())
        full.append(record)
    print("engineers on first alerts", sum(hits), "of", len(hits))
    if labels:
        actual, expected = np.asarray(labels, dtype=float).T
        print(
            "engineers per suspect",
            actual.sum(),
            "of",
            len(labels),
            "predicted count",
            expected.sum(),
            "Brier",
            ((actual - expected) ** 2).mean(),
        )
    return np.array(full)


def report(a):
    # Four games share a random opposing army. Rotate only for verification.
    blocks = a.reshape(-1, 4, 4).mean(axis=1)
    rng = np.random.default_rng(192)
    draws = blocks[rng.integers(len(blocks), size=(10000, len(blocks)))].mean(axis=1)
    for j, label in enumerate(("190", "191", "repeated", "once")):
        y = a[:, j]
        print(
            label,
            *(int(np.sum(y == s)) for s in (1, 0.5, 0)),
            y.mean(),
            "score CI",
            np.quantile(draws[:, j], [0.025, 0.975]),
            "delta vs 191",
            y.sum() - a[:, 1].sum(),
            "delta CI",
            np.quantile(draws[:, j] - draws[:, 1], [0.025, 0.975]),
        )


def load(source, repeated, once):
    with once.open() as o:
        for job, row in zip(
            once192.jobs(source, repeated), map(json.loads, o), strict=True
        ):
            yield *job, row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "repeated", "once"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    games.ev.web.setup()
    a = scores(load(args.source, args.repeated, args.once))
    report(a)
    for name, part in [("exploratory", a[:40]), ("remaining", a[40:])]:
        print(name, part.sum(axis=0))
