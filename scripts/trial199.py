"""Paired full continuations after exactly one policy decision at the drill root."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import relay_choice, relay_pair
from scripts import scenario199
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix


def policies():
    base = player()
    return base, relay_pair.Player(base), relay_choice.Player(base)


def choices(a, b, h):
    own = private_setup(a, 0)
    v = reconstruct(own, 0, 0, h)
    expected = [p.step(own, 0, 0, h) for p in policies()]
    old, prev, new = expected
    if old == prev and new != prev:
        raise ValueError("unexpected intervention")
    if old != prev and any(
        not isinstance(s, relay_pair.Cover) or (s.root, s.move, s.depth) != (v, m, 2)
        for m, s in expected[1:]
    ):
        raise ValueError("different commitment")
    # The baseline and both wrappers are stateless. Prove that even the plan
    # stays identical when the unseen opponent switches its engineer for an officer.
    for army in [a, b, *(draws(v, 2, 19921) if old != prev else ())]:
        for args in unchanged(v, army, 0, h):
            if army is a and args[1] == 0:
                continue
            for p, policy in zip(expected, policies(), strict=True):
                m, s = policy.step(*args)
                if p != (rotate(m, args[1]), s):
                    raise ValueError("different masked input decision")
    return expected


class Root:
    def __init__(self, p, k):
        self.p, self.k = p, k

    def step(self, own, seat, first, h, pending):
        active = self.p if len(h) == self.k else player()
        return active.step(own, seat, first, h, pending)


def continuation(b, h, index, m):
    k = len(h)

    def make():
        p = Root(policies()[index], k)
        return Prefix(p, h, 0), Prefix(player(), h, 1)

    line, y, *_ = games.verified(b, 0, make)
    if (
        line[:k] != h
        or line[k][:3] != [0, *m]
        or (index and y == 0 and len(line) <= k + 6)
    ):
        raise ValueError("changed prefix, move, or broken defence")
    return {"score": y, "tail": line[k:], "end": ending(b, 0, line)}


def run(job):
    i, right, a, b, h = job
    expected = choices(a, b, h)
    row = {"key": [i, right], "moves": [m for m, _ in expected]}
    if expected[0] == expected[1]:
        return row
    for name, army in (("engineer", a), ("officer", b)):
        results = [
            continuation(army, h, k, m)
            for k, (m, _) in enumerate(expected)
            if k < 2 or expected[1] != expected[2]
        ]
        row[name] = results
    return row


def verify_moves(army, h, record):
    # Recompute all three advertised root moves, including unchanged controls.
    args = private_setup(army, 0), 0, h[0][0] if h else 0, h
    expected = [list(p.step(*args)[0]) for p in policies()]
    if expected != record:
        raise ValueError("decisions do not reproduce")


def summary(path, split, *, recheck=False):
    if recheck:
        games.ev.web.setup()
    table = Counter()
    with path.open() as src:
        for (i, right, a, b, h), r in zip(
            scenario199.schedule(split), map(json.loads, src), strict=True
        ):
            if r["key"] != [i, right] or len(r["moves"]) != 3:
                raise ValueError("unexpected matchup")
            if recheck:
                verify_moves(a, h, r["moves"])
            old, first, second = r["moves"]
            table["roots", right] += 1
            if old == first:
                if first != second or "engineer" in r or "officer" in r:
                    raise ValueError("unexpected new choice")
                continue
            table["changed", right] += 1
            table["replaced", right] += int(first != second)
            print(i, right, old, first, second, flush=True)
            for name, army in (("engineer", a), ("officer", b)):
                rows = r[name]
                if len(rows) != 2 + int(first != second):
                    raise ValueError("missing result")
                for m, q in zip(r["moves"][: len(rows)], rows, strict=True):
                    line = h + q["tail"]
                    if (
                        not q["tail"]
                        or q["tail"][0][:3] != [0, *m]
                        or games.ev.arena.result(army, 0, line) != q["score"]
                        or ending(army, 0, line) != q["end"]
                    ):
                        raise ValueError("incorrect branch")
                scores = [q["score"] for q in rows]
                if len(scores) == 2:
                    scores.append(scores[-1])
                for k, z in enumerate(scores):
                    table[name, k] += z
                    table[name, "strong" if i % 2 == 0 else "weak", k] += z
                    table["result", k, z] += 1
                    tail = rows[min(k, len(rows) - 1)]["tail"]
                    if z == 0 and len(tail) <= 6:
                        if k:
                            raise ValueError("loss within a protected branch")
                        table["early losses", name] += 1
                    if (
                        k == 1
                        and first != second
                        and (
                            len(tail) > 1
                            and tail[1][2] == first[1]
                            and tail[1][3] in (1, 3)
                        )
                    ):
                        table["engineer removed", name] += 1
                table[name, "first", scores[1] - scores[0]] += 1
                table[name, "second", scores[2] - scores[1]] += 1
    print(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=scenario199.SPLITS)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        games.write(a.output, a.workers, run, scenario199.schedule(a.split))
    summary(a.output, a.split, recheck=a.summary)
