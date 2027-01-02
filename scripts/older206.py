"""Earlier machine games are diagnostics, never paired opening scores for 191."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup
from junqi.search import press206 as policy
from scripts import check206, samples203
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix


def tasks(root, counts):
    for i, (group, b, f, h) in enumerate(samples203.references(root)):
        counts["games"] += 1
        for seat in (0, 1):
            key = (group, i, seat)
            a, t, line = games.orient(b, f, h, seat)
            for k, proposal in check206.inspect(
                (key, a, t, line, None), counts
            ).items():
                yield (*key, k + 1), a, t, line[:k], tuple(line[k][1:3]), proposal


def run(job):
    key, b, f, h, old, proposal = job
    own = private_setup(b, 0)
    before = player().step(own, 0, f, h)[0]
    after = policy.Player(player()).step(own, 0, f, h)[0]
    r = {
        "key": key,
        "recorded": old,
        "before": before,
        "after": after,
        "conditional": proposal.conditional,
    }
    if before == after or tuple(before) != old:
        return r
    if tuple(after) != proposal.move:
        raise ValueError("unexpected choice")
    for mode in ("base", "candidate"):

        def make(mode=mode):
            bot = player() if mode == "base" else policy.Player(player())
            return Prefix(bot, h, 0), Prefix(player(), h, 1)

        line, y, *_ = games.verified(b, f, make)
        expected = old if mode == "base" else proposal.move
        if line[: len(h)] != h or tuple(line[len(h)][1:3]) != expected:
            raise ValueError("wrong first move")
        r[mode] = {"score": y, "ending": ending(b, f, line), "tail": line[len(h) :]}
    print(
        key,
        r["conditional"],
        old,
        after,
        r["base"]["score"],
        r["candidate"]["score"],
        flush=True,
    )
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    c = Counter()
    jobs = list(tasks(args.root, c))
    print(len(jobs), c, flush=True)
    games.write(args.out, args.workers, run, jobs)
    rows = list(map(json.loads, args.out.read_text().splitlines()))
    print(
        Counter(
            (r["conditional"], r["base"]["score"], r["candidate"]["score"])
            for r in rows
            if "base" in r
        )
    )
