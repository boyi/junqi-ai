"""Targeted regression from old 182 vs 140 machine games. Never select by score."""

import argparse
from dataclasses import asdict
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import conditional192, cost193, gate193, relay_trial
from scripts.fresh192 import games
from scripts.reexposure_match import role


def source(paths):
    for path, expected in zip(paths, ("184", "184b"), strict=True):
        for g in games.stream(path):
            if g["group"] != expected:
                raise ValueError("unexpected archive")
            for side in (0, 1):
                yield role(g, side)


def scan(g):
    key = g["group"], g["game"], g["side"]
    own = private_setup(g["board"], 0)
    f, h = g["first"], g["events"]
    k = conditional192.screen(own, f, h)
    result = {"key": key, "at": k}
    if k is None:
        return result
    v = reconstruct(own, 0, f, h[:k])
    old = tuple(h[k][1:3])
    m, panels = cost193.assess(games.ev.web.player.actor, v, old)
    result.update(
        quote=asdict(gate193.Quote(k, old, m, panels)), selected=cost193.robust(panels)
    )
    return result


def replay(g):
    row = scan(g)
    if not row.get("selected"):
        return row
    b, f = g["board"], g["first"]
    rival = games.ev.web.player
    h, y, *_ = games.verified(b, f, lambda: (relay_trial.Record(False), rival))
    line, z, a, w = games.verified(b, f, lambda: (gate193.Player(), rival))
    q = a[0].quote
    if q != w[0].quote or a[0].inputs != w[0].inputs:
        raise ValueError("seat changed quote")
    row.update(before=y, after=z, changed=h != line)
    if q:
        gate193.verify(a[0], b, f)
        row["actual"] = asdict(q)
    change = q and cost193.robust(q.panels)
    if change:
        k = q.ply
        if (
            line[:k] != h[:k]
            or tuple(h[k][1:3]) != q.old
            or tuple(line[k][1:3]) != q.new
            or (z == 0 and len(line) <= k + 6)
        ):
            raise ValueError("incorrect intervention")
        row["end"] = [len(h), len(line)]
    elif line != h or y != z:
        raise ValueError("unexpected change")
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs=2, type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, replay, source(a.inputs))
