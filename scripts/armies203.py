"""Vary only the unknown enemy formation at the skipped sure recapture."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import reclaim203
from scripts import fresh202
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending

FIXTURE = Path(__file__).resolve().parents[1] / "tests/free203.json"
PAIR = ((51, 50), (51, 54))


def jobs():
    _, b, f = list(fresh202.openings())[35]
    h = json.loads(FIXTURE.read_text())
    v = reconstruct(private_setup(b, 0), 0, f, h)
    armies = [b, *draws(v, 8, 20318)]
    if len(set(map(tuple, armies))) != 9:
        raise ValueError("duplicate formation")
    for i, a in enumerate(armies):
        yield i, a, f, h, v


def run(job):
    i, b, f, h, v = job
    reference = None
    for own, s, t, raw in unchanged(v, b, f, h):
        proposals = []
        for policy in (player(), reclaim203.Player(player())):
            m, post = policy.step(own, s, t, raw)
            proposals.append((rotate(m, s), post))
        if tuple(m for m, _ in proposals) != PAIR or proposals[0][1] != proposals[1][1]:
            raise ValueError("different cold response")
        if reference is not None and reference != proposals:
            raise ValueError("changed plan after swapping seats")
        reference = proposals
    lines = []
    for m, post in reference:
        g = Game(b, f)
        for e in h:
            if g.step(tuple(e[1:3])) != e:
                raise ValueError("inconsistent prefix")
        event = g.step(m)
        a, t, prefix = games.orient(b, f, h + [event], 1)
        after, y = fresh202.branch(a, t, prefix, (None, post))
        tail = [event] + games.orient(a, t, after, 1)[2]
        if games.ev.arena.result(b, f, h + tail) != 1 - y:
            raise ValueError("incorrect result")
        lines.append({"score": 1 - y, "tail": tail})
    return {"world": i, "lines": lines}


def report(path):
    counts = Counter()
    with path.open() as src:
        for job, row in zip(jobs(), map(json.loads, src), strict=True):
            i, b, f, h, _ = job
            if row["world"] != i:
                raise ValueError("mismatched world")
            for m, r in zip(PAIR, row["lines"], strict=True):
                tail = r["tail"]
                y = games.ev.arena.result(b, f, h + tail)
                if tuple(tail[0][1:3]) != m or y != r["score"]:
                    raise ValueError("incorrect continuation")
                print(i, m, y, len(h + tail), ending(b, f, h + tail))
                if i:
                    counts[m] += y
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.out, a.workers, run, jobs())
    report(a.out)
