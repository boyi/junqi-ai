"""Re-test all score regressions ending on the fourth reply, from the opening."""

import argparse
import json
from pathlib import Path

from junqi.search.renew207 import Extended
from scripts import duel207, field207
from scripts.fresh198 import games, player
from scripts.last192 import ending


def cases(source, results):
    for job, r in zip(source, results, strict=True):
        key, _b, _f, _h, y = job
        if r["key"] != list(key) or y != r["base"]:
            raise ValueError("incorrect control")
        if r["score"] == 0 and y > 0 and len(r["tail"]) == 8:
            yield job, r


def run(item):
    (key, b, f, h, y), r, path, sacrifice = item
    nets = duel207.load(path)

    def make():
        return Extended(player(), nets, sacrifice=sacrifice), player()

    line, z, left, right = games.verified(b, f, make)
    a, b2 = left[0], right[0]
    if (a.change, a.renewed) != (b2.change, b2.renewed):
        raise ValueError("inconsistent decisions")
    k = r["ply"] - 1
    old = h[:k] + r["tail"]
    if (
        not a.change
        or a.change[0] != k
        or line[: k + 2] != old[: k + 2]
        or ending(b, f, old) != r["end"]
        or games.ev.arena.result(b, f, old) != r["score"]
    ):
        raise ValueError("incorrect divergence")
    j = next((i + 1 for i, (s, t) in enumerate(zip(old, line)) if s != t), None)
    if not a.renewed and line != old:
        raise ValueError("unexpected change")
    print(key, k + 1, a.renewed, j, y, r["score"], z, len(line), flush=True)
    return {
        "key": key,
        "renewed": a.renewed,
        "ply": j,
        "tail": line[k:],
        "score": z,
        "end": ending(b, f, line),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sacrifice", action="store_true")
    a = p.parse_args()
    data = list(field207.read(a.source))
    with a.paired.open() as stream:
        rows = list(map(json.loads, stream))
    duel207.report(data, a.paired)
    jobs = [(*t, a.weights, a.sacrifice) for t in cases(data, rows)]
    games.write(a.out, 2, run, jobs)
