"""Ablate repeated interventions. Each policy instance belongs to a single game."""

import argparse
import json
from pathlib import Path

from scripts import conditional192, fresh192
from scripts.fresh192 import games


class Once(conditional192.Player):
    def step(self, own, side, first, h, pending=None):
        if self.changes:
            return self.base.step(own, side, first, h, pending)
        return super().step(own, side, first, h, pending)


def validate(i, r, result):
    if result["game"] != i or result["before"] != r["score"]:
        raise ValueError("wrong control")
    entries = result["entries"]
    h = r["events"]
    if not entries:
        if "tail" in result or result["score"] != r["score"]:
            raise ValueError("unexplained difference")
        return h
    k = entries[0]
    line = h[:k] + result["tail"]
    if (
        result["screen"] is None
        or not 0 <= result["screen"] <= k < len(h)
        or k >= len(line)
        or line[k] == h[k]
        or sorted(set(entries)) != entries
        or any(not 0 <= t < len(line) or line[t][0] != 0 for t in entries)
    ):
        raise ValueError("bad intervention")
    if games.ev.arena.result(r["board"], r["first"], line) != result["score"]:
        raise ValueError("wrong result")
    return line


def ablate(job):
    i, r, result = job
    line = validate(i, r, result)
    entries = result["entries"]
    if len(entries) <= 1:
        return result
    once = conditional192.run((i, r), Once)
    second = entries[1]
    other = validate(i, r, once)
    if (
        once["entries"] != entries[:1]
        or other[:second] != line[:second]
        or second >= len(other)
        or other[second] == line[second]
    ):
        raise ValueError("bad second divergence")
    return once


def jobs(source, candidates):
    with candidates.open() as f:
        for i, (r, result) in enumerate(
            zip(fresh192.read(source), map(json.loads, f), strict=True), 1
        ):
            yield i, r, result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("candidates", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, ablate, jobs(a.source, a.candidates))
