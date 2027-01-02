"""Cold continuations on previously identified problems. Not an independent test."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.models.flag_signal import draws
from junqi.search import axis, intercept
from junqi.search.rescue import Defence
from scripts import drill200, forks198, fresh199
from scripts.last192 import ending
from scripts.paired200 import Trace, games, player
from scripts.save_worlds import Prefix

KEYS = ((24, 16), (24, 38), (3, 46), (28, 87), (59, 48), (69, 26))


def jobs(control, prior):
    rows = dict(fresh199.read(control))
    for number, ply in KEYS:
        r = rows[number]
        i = ply - 1
        s = r["events"][i][0]
        b, f, line = games.orient(r["board"], r["first"], r["events"], s)
        yield (199, number, ply), b, f, line[:i]
    b, f, h, _ = forks198.position(prior, 60, 11)
    yield (198, 60, 11), b, f, h


def run(job):
    key, b, f, h = job
    v = reconstruct(private_setup(b, 0), 0, f, h)
    alt = next(iter(draws(v, 1, 20037)))
    choices = drill200.check_root(b, alt, h, f)
    out = {"key": key}
    for name, select, move in zip(
        ("left", "right"), (axis.left, axis.right), choices, strict=True
    ):

        def make(select=select):
            return Prefix(Trace(player(), select), h, 0), Prefix(player(), h, 1)

        line, y, x, z = games.verified(b, f, make)
        if (
            h != line[: len(h)]
            or line[len(h)][:3] != [0, *move]
            or x[0].player.plans != z[0].player.plans
        ):
            raise ValueError("changed continuation")
        out[name] = {"score": y, "tail": line[len(h) :]}
    return out


def report(control, prior, source):
    with source.open() as src:
        for (key, b, f, h), r in zip(
            jobs(control, prior), map(json.loads, src), strict=True
        ):
            if r["key"] != list(key):
                raise ValueError("wrong position")
            d = Defence(reconstruct(private_setup(b, 0), 0, f, h))
            for name in ("left", "right"):
                q = r[name]
                line = h + q["tail"]
                if not q["tail"] or games.ev.arena.result(b, f, line) != q["score"]:
                    raise ValueError("empty or incorrect continuation")
                m = tuple(q["tail"][0][1:3])
                n = max((k for k in (1, 2, 3) if intercept.holds(d, [m], k)), default=0)
                print(*key, name, m, n, q["score"], len(line), ending(b, f, line))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        games.write(a.output, a.workers, run, jobs(a.control, a.prior))
    report(a.control, a.prior, a.output)
