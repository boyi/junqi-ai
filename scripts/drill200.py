"""Two hidden formations per public position. Continue the whole policy in one frame."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import axis
from junqi.search.reflection import action, flip, reflected
from scripts import scenario199, trial199
from scripts.branch_audit import unchanged
from scripts.paired200 import Trace, games, player
from scripts.save_worlds import Prefix


def check_root(a, b, h, first=0):
    v = reconstruct(private_setup(a, 0), 0, first, h)
    result = []
    for select in (axis.left, axis.right):
        p = axis.Player(player(), select)
        move, plan = p.step(private_setup(a, 0), 0, first, h)
        for army in (a, b, *draws(v, 2, 20031)):
            for args in unchanged(v, army, first, h):
                own, s, f, raw = args
                for mirror in (False, True):
                    sample = (
                        p.step(flip(own), s, f, reflected(raw))
                        if mirror
                        else p.step(*args)
                    )
                    m, post = sample
                    if (rotate(action(m) if mirror else m, s), post) != (move, plan):
                        raise ValueError(
                            "orientation, seat or identity changed the decision"
                        )
        result.append(move)
    return result


def jobs(prior=None):
    previous = None
    if prior:
        trial199.summary(prior, "test")
        with prior.open() as f:
            previous = list(map(json.loads, f))
    for i, right, a, b, h in scenario199.schedule("test"):
        if right:
            continue
        row = previous[2 * i] if previous else {}
        yield i, a, b, h, {k: row[k][0] for k in ("engineer", "officer") if k in row}


def play(b, h, select, move):
    def make():
        return Prefix(Trace(player(), select), h, 0), Prefix(player(), h, 1)

    line, y, primary, other = games.verified(b, 0, make)
    if (
        line[: len(h)] != h
        or line[len(h)][:3] != [0, *move]
        or primary[0].player.plans != other[0].player.plans
    ):
        raise ValueError("different prefix, plans or root move")
    return {"tail": line[len(h) :], "score": y}


def run(job):
    i, a, b, h, prior = job
    old, new = check_root(a, b, h)
    out = {"i": i, "moves": [old, new]}
    for name, army in (("engineer", a), ("officer", b)):
        first = prior.get(name) or play(army, h, axis.left, old)
        out[name] = [first, play(army, h, axis.right, new)]
    return out


def verify(b, h, m, result):
    line = h + result["tail"]
    if (
        not result["tail"]
        or line[len(h)][:3] != [0, *m]
        or games.ev.arena.result(b, 0, line) != result["score"]
    ):
        raise ValueError("wrong move or result")


def summary(path):
    table = Counter()
    with path.open() as src:
        for (i, a, b, h, _), r in zip(jobs(), map(json.loads, src), strict=True):
            if r["i"] != i or len(r["moves"]) != 2:
                raise ValueError("different drill")
            for name, army in (("engineer", a), ("officer", b)):
                for j, (m, q) in enumerate(zip(r["moves"], r[name], strict=True)):
                    verify(army, h, m, q)
                    table[name, j, q["score"]] += 1
                    if not q["score"] and len(q["tail"]) <= 6:
                        table[name, j, "quick"] += 1
                before, after = r[name]
                table[name, "swing", after["score"] - before["score"]] += 1
            table["moved", r["moves"][0][0] == 50, r["moves"][1][0] == 50] += 1
    print(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        games.write(a.output, a.workers, run, jobs(a.reuse))
    summary(a.output)
