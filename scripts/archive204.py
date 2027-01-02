"""Read paired 191 self-play. The arbiter checks the openings and scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import extended_defence

from junqi.envs.game import Memory, private_setup
from junqi.search import reclaim203
from junqi.search.rescue import Defence
from scripts import first203, fresh198, fresh199, fresh201, fresh202, fresh203, fresh204
from scripts.fresh198 import games


def sources(root):
    for n, name, make in (
        (198, "base", fresh198.openings),
        (199, "control", fresh199.openings),
        (201, "control", lambda: fresh202.openings(fresh201.SEED)),
        (202, "fresh", fresh202.openings),
        (203, "fresh", fresh203.openings),
    ):
        with (root / str(n) / name).open() as src:
            for row, r in zip(make(), map(json.loads, src), strict=True):
                i, b, f = row[0], row[-2], row[-1]
                h, y = r["events"], r["score"]
                if (i, b, f) != (
                    r["block"],
                    r.get("board", b),
                    r["first"],
                ) or games.ev.arena.result(b, f, h) != y:
                    raise ValueError("bad previous game")
                for s in (0, 1):
                    key, *data = fresh204.perspective((i, b, f), h, y, s)
                    yield (n, *key), *data


def decisions(b, f, h):
    mem = Memory(private_setup(b, 0), 0, f)
    for k, event in enumerate(h):
        if not event[0]:
            yield k, mem.decision(), tuple(event[1:3])
        mem.push(event)


def inspect(v, old):
    i, j = old
    if v.board[i] != 10 or v.board[j] != -13:
        return
    if not v.history or v.history[-1][2:4] != (j, 1):
        return "attack"
    options = reclaim203.alternatives(v)
    return min(
        (kind for (x, _), kind in options.items() if v.board[x] != 10),
        key=reclaim203.ORDER.index,
        default="alone",
    )


def intervention(job, row):
    key, b, f, h, y = job
    if row["key"] != list(key):
        raise ValueError("wrong game")
    if "ply" not in row:
        if y != row["score"] or "tail" in row:
            raise ValueError("unexplained change")
        return
    k = row["ply"] - 1
    line = h[:k] + row["tail"]
    if games.ev.arena.result(b, f, line) != row["score"]:
        raise ValueError("wrong fork outcome")
    v = next(v for t, v, _ in decisions(b, f, h) if t == k)
    m = tuple(line[k][1:3])
    if m != reclaim203.select(v, tuple(h[k][1:3])):
        raise ValueError("inconsistent recapture")
    if v.board[m[0]] == 10:
        return k, line


def report(root, back):
    usage = Counter()
    changes = Counter()
    urgent = 0
    with back.open() as src:
        for job in sources(root):
            key, b, f, h, y = job
            for k, v, m in decisions(b, f, h):
                kind = inspect(v, m)
                if kind is not None:
                    usage[kind] += 1
                    if y < 1:
                        d = Defence(v)
                        if extended_defence(
                            v.board, d.masks, v.quiet, m, 3, False, 25000
                        ):
                            urgent += 1
                            print(
                                "loss within three",
                                key,
                                k + 1,
                                m,
                                len(d.check(v.actions, 3, True)),
                            )
            if key[0] > 201:
                continue
            row = json.loads(src.readline())
            result = intervention(job, row)
            if result:
                k, line = result
                z = row["score"]
                changes[z - y] += 1
                print(key, k + 1, h[k][1:3], line[k][1:3], y, z)
        if src.read():
            raise ValueError("extra rows")
    print(usage, changes, "urgent", urgent)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("back", type=Path)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.generate:
        games.write(
            args.back,
            args.workers,
            first203.run,
            [job for job in sources(args.root) if job[0][0] <= 201],
        )
    report(args.root, args.back)
