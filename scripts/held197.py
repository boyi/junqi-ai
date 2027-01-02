"""A separate test of search plus the high-priority veto, on frozen 140 games."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup
from junqi.models import gate_return
from junqi.search import gate_trade
from scripts import pairs197
from scripts.pairs197 import games


def records(files):
    for name, path in zip(("178", "179", "180", "181"), files, strict=True):
        for r in games.stream(path):
            if (
                r["group"] != name
                or games.ev.arena.result(r["board"], r["first"], r["events"])
                != r["score"]
            ):
                raise ValueError("wrong test control")
            yield r


def possible(actor, own, f, h, t):
    """Ignore commitments. Even a later positive forces a full replay."""
    mem = Memory(own, 0, f)
    for k, event in enumerate(h):
        side, i, j = event[:3]
        if k >= t and not side and mem.board[j] == -13:
            v = mem.decision()
            old = (i, j)
            if (
                gate_trade.opening(v, old)
                and gate_trade.preserve_attack(actor, v, old, None)
                and gate_return.select(actor, v, old)
            ):
                return True
        mem.push(event)
    return False


def run(job):
    def make():
        return games.ev.web.player

    key, b, f, h, y, t = job
    if not possible(make().actor, private_setup(b, 0), f, h, t):
        return {"key": key, "screen": t, "score": y, "base": y}
    return pairs197.compare(
        job, make, make, gate_trade.preserve_attack, gate_return.select
    )


def summary(files, output):
    groups = {}
    counts = Counter()

    def checked():
        for r in records(files):
            # The two own layouts and both first players face a common rival.
            groups.setdefault((r["group"], (r["game"] - 1) // 4), 0.0)
            yield r

    with output.open() as f:
        for job, row in zip(pairs197.jobs(checked()), map(json.loads, f), strict=True):
            key, b, first, h, y, t = job
            if tuple(row["key"]) != key or row["screen"] != t or row["base"] != y:
                raise ValueError("different control")
            if row.get("take"):
                k = row["k"]
                if not t <= k < len(h) or h[k][:3] != [0, *row["old"]]:
                    raise ValueError("wrong root")
                line = h[:k] + row["tail"]
                if (
                    len(line) <= k
                    or line[k][:3] != [0, *row["offer"]["move"]]
                    or games.ev.arena.result(b, first, line) != row["score"]
                ):
                    raise ValueError("invalid terminal line")
                gain = row["score"] - y
                groups[key[0], (key[1] - 1) // 4] += gain
                counts[gain] += 1
                print(key, k + 1, row["old"], row["offer"]["move"], gain)
            elif row["score"] != y or ("tail" in row and row["tail"] != h[row["k"] :]):
                raise ValueError("unexpected result for retained move")
    gains = list(groups.values())
    if len(gains) != 176:
        raise ValueError("incomplete held-out schedule")
    sample = np.random.default_rng(19742).choice(
        gains, (10000, len(gains)), replace=True
    )
    print(
        "delta",
        sum(gains),
        "changes",
        counts,
        "95% interval in points",
        np.quantile(sample.sum(axis=1), [0.025, 0.975]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summary(a.files, a.output)
    else:
        games.write(a.output, a.workers, run, pairs197.jobs(records(a.files)))
