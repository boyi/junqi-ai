"""Retest the 40 diagnostic continuations from 190, including its missed defence."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import mine_guard, relay_guard
from scripts.relay_variants import replay
from scripts.secured_attack_trial import games, jobs


def probe(g, row, previous):
    if row["key"] != previous["key"] or row["flip"] != previous["flip"]:
        raise ValueError("different continuation")
    b, f = g["board"], g["key"][3]
    h = g["prefix"] + row["base_line"]
    if "ply" in previous:
        h = h[: previous["ply"]] + previous["tail"]
    y = previous["after"]
    prefix = g["prefix"][:-2]
    if (
        h[: len(prefix)] != prefix
        or games.ev.arena.result(b, f, h) != y
        or len(h) != previous["lengths"][1]
    ):
        raise ValueError("inconsistent reference")
    out = {"key": g["key"], "before": y, "after": y}
    for k in range(len(prefix), len(h), 2):
        old = tuple(h[k][1:3])
        v = reconstruct(private_setup(b, 0), 0, f, h[:k])
        d = relay_guard.alarm(v, old)
        if d is None or not any(
            m != old and mine_guard.holds(d, m, 3, 30000)
            for m in relay_guard.candidates(d)
        ):
            continue
        for change in (False, True):
            left, right = (replay(b, f, prefix, seat, change, False) for seat in (0, 1))
            if left != right:
                raise ValueError("changed by seat")
            score, tail = left
            if not change and (prefix + tail != h or score != y):
                raise ValueError("failed to reproduce 190")
            if change and prefix + tail != h:
                new = prefix + tail
                t = next(
                    i for i, (a, z) in enumerate(zip(h, new, strict=False)) if a != z
                )
                if t < k or h[t][0]:
                    raise ValueError("early or rival intervention")
                out.update(
                    ply=t, old=h[t][1:3], move=new[t][1:3], after=score, length=len(new)
                )
        break
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("--batch", nargs=3, action="append", required=True, type=Path)
    args = p.parse_args()
    games.ev.web.setup()
    with args.reference.open() as src:
        for (g, row), previous in zip(
            jobs(args.batch), map(json.loads, src), strict=True
        ):
            print(json.dumps(probe(g, row, previous)), flush=True)
