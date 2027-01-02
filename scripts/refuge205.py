"""Exploratory: would sheltering without a double attack transfer to older games?"""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, rotate
from junqi.models.flag_signal import draws
from junqi.search import tempo205 as p
from scripts import archive204, samples203
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix


def propose(v, old):
    if not p.screening(v, old) or not v.board[old[1]]:
        return
    if v.board.index(12) % 5 < 2:
        new = propose(p.mirror(v), p.action(old))
        return p.action(new) if new else None
    d = p.Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes:
        return
    (other,) = {i for i, _ in v.actions} - {old[0]}
    if not p.collapse(d, old, other):
        return
    for m in sorted(v.actions):
        if m[0] != other or m[1] not in p.CAMPS or v.board[m[1]] or m not in g.allowed:
            continue
        if p.coverage_status(v.board, d.masks, v.quiet, m, 2, 16000) is True:
            return m


def candidates(root):
    for n, (batch, b, f, h) in enumerate(samples203.references(root)):
        for seat in (0, 1):
            a, t, line = games.orient(b, f, h, seat)
            for k, v, old in archive204.decisions(a, t, line):
                if v.board[old[1]] and (m := propose(v, old)):
                    yield (batch, n, seat, k + 1), a, t, line[:k], old, m


class Shelter:
    def __init__(self, base, at):
        self.base = base
        self.at = at

    def step(self, own, seat, f, h, pending):
        result = self.base.step(own, seat, f, h, pending)
        if len(h) != self.at:
            return result
        a, state = result
        if pending is not None or not isinstance(state, p.State) or not p.free(state):
            return result
        v = p.reconstruct(own, seat, f, h)
        m = propose(v, rotate(a, seat))
        if m is None:
            return result
        return rotate(m, seat), p.four.Cover(state, v, m, 1)


def run(job):
    key, b, f, h, old, m = job
    v = p.reconstruct(private_setup(b, 0), 0, f, h)
    if propose(p.mirror(v), p.action(old)) != p.action(m):
        raise ValueError("asymmetric withdrawal")
    for a in [b, *draws(v, 2, 20570 + len(h))]:
        for args in unchanged(v, a, f, h):
            if propose(p.reconstruct(*args), old) != m:
                raise ValueError("hidden assignment changed shelter")
    row = {"key": key, "moves": [old, m]}
    control = player()
    actual, state = control.step(private_setup(b, 0), 0, f, h)
    if tuple(actual) != old or not isinstance(state, p.State) or not p.free(state):
        return row
    for tag in ("control", "shelter"):

        def make(tag=tag):
            bot = control if tag == "control" else Shelter(control, len(h))
            return Prefix(bot, h, 0), Prefix(control, h, 1)

        line, score, *_ = games.verified(b, f, make)
        expected = old if tag == "control" else m
        if line[: len(h)] != h or tuple(line[len(h)][1:3]) != expected:
            raise ValueError("wrong intervention")
        row[tag] = {
            "tail": line[len(h) :],
            "score": score,
            "ending": ending(b, f, line),
        }
    print(key, old, m, row["control"]["score"], row["shelter"]["score"], flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = list(candidates(args.root))
    print("eligible", len(jobs), flush=True)
    games.write(args.out, args.workers, run, jobs)
    rows = list(map(json.loads, args.out.read_text().splitlines()))
    delta = Counter(
        r["shelter"]["score"] - r["control"]["score"] for r in rows if "control" in r
    )
    print(delta, sum(k * n for k, n in delta.items()))
