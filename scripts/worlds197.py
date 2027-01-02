"""Condition on a public prefix. Change only the opposing deployment, then play out."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.models.flag_signal import draws
from junqi.models.gate_return import select
from junqi.search import gate_trade
from scripts import open195, rail194
from scripts.branch_audit import unchanged
from scripts.pairs197 import games
from scripts.save_worlds import Prefix


def cases(d):
    for group, i, seat, k in (
        ("confirm", 24, 0, 51),
        ("181", 82, 1, 46),
        ("first", 79, 1, 51),
        ("178", 170, 0, 55),
    ):
        if group in ("first", "confirm"):
            rows = open195.read(
                d / "195" / ("confirm" if group == "confirm" else "control"),
                group == "confirm",
            )
        else:
            rows = games.stream(d / group / "base")
        r = list(rows)[i - 1]
        if group.isdigit() and r["group"] != group:
            raise ValueError("incorrect schedule")
        b, f, h = games.orient(r["board"], r["first"], r["events"], seat)
        if h[k][0] != 0:
            raise ValueError("wrong side")
        yield (group, i), b, f, h[:k], tuple(h[k][1:3])


def incumbent(key):
    return games.ev.web.player if key[0].isdigit() else rail194.Record().player


def jobs(d, n):
    games.ev.web.setup()
    for key, b, f, h, old in cases(d):
        v = reconstruct(private_setup(b, 0), 0, f, h)
        offer = select(incumbent(key).actor, v, old)
        if not offer or not gate_trade.preserve_attack(None, v, old, offer):
            raise ValueError("no search proposal")
        armies = [b, *draws(v, n, 19751)]
        if n <= 0 or len(set(map(tuple, armies))) != n + 1:
            raise ValueError("need distinct draws")
        for j, army in enumerate(armies):
            list(unchanged(v, army, f, h))
            yield key, j, army, f, h, v, old, offer


def play(job):
    key, j, b, f, h, v, old, offer = job

    # Reuse the same masked search only when both its inputs are exactly equal.
    def cached(_actor, root, requested):
        if (root, requested) != (v, old):
            raise ValueError("different position or prior decision")
        return offer

    row = {"key": key, "draw": j, "fixed": offer.fixed}
    for label, move in (("old", old), ("new", offer.move)):

        def make(label=label):
            p = incumbent(key)
            if label == "new":
                p = gate_trade.Player(p, gate_trade.preserve_attack, cached)
            return Prefix(p, h, 0), Prefix(incumbent(key), h, 1)

        line, y, a, z = games.verified(b, f, make)
        k = len(h)
        if line[:k] != h or tuple(line[k][1:3]) != move:
            raise ValueError("different masked choice")
        if label == "new":
            t = a[0].player.trial
            if (
                not t
                or not t[-1]
                or z[0].player.trial != t
                or (y == 0 and len(line) <= k + 4)
            ):
                raise ValueError("inconsistent plan")
        row[label] = y
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, play, jobs(a.directory, a.count))
    with a.output.open() as src:
        rows = list(map(json.loads, src))
    for key in sorted({tuple(r["key"]) for r in rows}):
        first, *others = [r for r in rows if tuple(r["key"]) == key]
        print(
            key,
            first["fixed"],
            first["old"],
            first["new"],
            sum(r["old"] for r in others),
            sum(r["new"] for r in others),
            Counter(r["new"] - r["old"] for r in others),
        )
