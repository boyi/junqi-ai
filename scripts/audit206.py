"""Paired replays from the opening. Reuse a control only up to the first change."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import rotate
from junqi.models.flag_signal import draws
from junqi.search import press206 as p
from scripts import archive204, audit205, fresh205, fresh206
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending


def archived(root):
    yield from audit205.archive(root)
    for key, b, f, h, y in fresh205.read(root / "205" / "fresh"):
        yield (205, *key), b, f, h, y


def screen(job):
    _key, b, f, h, _ = job
    found = {}
    for k, v, m in archive204.decisions(b, f, h):
        options = p.options(v, m)
        if not options:
            continue
        if p.options(p.mirror(v), p.action(m)) != tuple(map(p.action, options)):
            raise ValueError("asymmetric options")
        for army in [b, *draws(v, 2, 20600 + k)]:
            for args in unchanged(v, army, f, h[:k]):
                if p.options(p.reconstruct(*args), m) != options:
                    raise ValueError("choice set depends on hidden board or seat")
        found[k] = options
    return found


class Trace:
    def __init__(self, base):
        self.base = base
        self.first = None

    def step(self, own, seat, f, h, state):
        args = own, seat, f, h
        a, post = self.base.step(*args, state)
        if (
            self.first is None
            and p.free(state)
            and isinstance(post, p.State)
            and p.free(post)
        ):
            v = p.reconstruct(*args)
            old = rotate(a, seat)
            options = p.options(v, old)
            if options:
                m = options[0]
                self.first = len(h), old, options
                return rotate(m, seat), p.mine_guard.Pending(post, v, m, 2)
        return a, post


def trial(item):
    job, found = item
    key, b, f, h, y = job
    line, z, straight, inverted = games.verified(
        b, f, lambda: (Trace(player()), player())
    )
    change = straight[0].first
    if change != inverted[0].first:
        raise ValueError("seat changed the decision")
    r = {"key": key, "base": y, "score": z}
    if change:
        k, m, options = change
        if (
            line[:k] != h[:k]
            or found[k] != options
            or tuple(h[k][1:3]) != m
            or tuple(line[k][1:3]) != options[0]
        ):
            raise ValueError("wrong intervention")
        r.update(ply=k + 1, tail=line[k:], ending=ending(b, f, line))
    elif h != line or y != z:
        raise ValueError("unexplained change")
    print(key, change, y, z, len(line), flush=True)
    return r


def schedule(source):
    for job in source:
        if found := screen(job):
            yield job, found


if __name__ == "__main__":
    t = argparse.ArgumentParser()
    t.add_argument("path", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--archive", action="store_true")
    t.add_argument("--workers", type=int, default=3)
    args = t.parse_args()
    source = list((archived if args.archive else fresh206.read)(args.path))
    jobs = list(schedule(source))
    print(len(source), len(jobs), sum(len(f) for _, f in jobs), flush=True)
    games.write(args.out, args.workers, trial, jobs)
    counts = Counter()
    with args.out.open() as stream:
        for ((key, b, f, h, y), _), r in zip(
            jobs, map(json.loads, stream), strict=True
        ):
            line = h if "ply" not in r else h[: r["ply"] - 1] + r["tail"]
            if (
                list(key) != r["key"]
                or y != r["base"]
                or games.ev.arena.result(b, f, line) != r["score"]
            ):
                raise ValueError("bad replay summary")
            counts[y, r["score"]] += 1
    print(counts, sum((b - a) * n for (a, b), n in counts.items()))
