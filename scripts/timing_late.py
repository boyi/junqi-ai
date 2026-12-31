"""Post-hoc benchmark. Do not consume the chance to defend by declining a costly attack."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts import timing_report as report

data = report.data
pe = report.search.pe
timing = report.timing


def affordable(c):
    a, b = c.move
    return c.root.board[a] < 7 or c.root.board[b] == 0


class Block(timing.Offer):
    def accept(self, mode):
        return mode == "later" and affordable(self)


class Later:
    MODES = ("later",)

    @staticmethod
    def propose(actor, v, old):
        c = timing.propose(actor, v, old)
        return Block(**vars(c)) if c else None


def reuse(row):
    key = ""
    for _ in range(2):
        node = row["nodes"].get(key)
        if not node:
            return "00"
        if not node["x"][-2]:
            return (key + "1").ljust(2, "0")
        key += "0"
    return None


@torch.no_grad()
def extend(item):
    job, row = item
    key = reuse(row)
    if key:
        return {"game": row["game"], "key": key, "score": data.outcome(row, key)}
    group, i, version, r = job
    actor = pe.controller(version).actor
    b, h, first = r["board"], r["events"], r["first"]
    own = report.private_setup(b, 0)
    start = row["nodes"]["0"]["at"] + 2
    c = next((p for p in data.scan(actor, own, first, h, start) if affordable(p)), None)
    result = {"game": i, "key": "00", "score": row["base"]}
    if c is None:
        return result
    if group is None:
        branch = data.plain.draw(actor, c, {**r, "initial": b}, True)
    else:
        offers = pe.screen(actor, own, first, h, strategy=Later)
        seen, c, _, line, y = pe.play(version, r, "later", offers, strategy=Later)
        if not c:
            return result
        if [len(x.root.history) for x in seen[:2]] != [
            row["nodes"][s]["at"] for s in ("", "0")
        ]:
            raise ValueError("earlier veto differs")
        branch = report.search.branch(c, h, line, y)
    t = len(c.root.history)
    if (
        t < start
        or not affordable(c)
        or branch["score"] != pe.arena.result(b, first, h[:t] + branch["suffix"])
    ):
        raise ValueError("wrong late opportunity")
    return {
        "game": i,
        "key": "later",
        "score": branch["score"],
        "branch": branch,
        "node": data.describe(actor, c),
    }


def run(source, output, positions, runs, known, workers):
    if bool(positions) == bool(runs) or known and not runs:
        raise ValueError("expected one dataset")
    pe.arena.search.setup()
    items = list(
        report.quick(positions, source, 4500136, 1024)
        if positions
        else report.strong(runs, source, known)
    )
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=pe.arena.search.setup) as pool,
    ):
        gains = 0.0
        for (job, row), extra in zip(
            items, pool.map(extend, items, chunksize=8), strict=True
        ):
            print(json.dumps(extra, separators=(",", ":")), file=f, flush=True)
            if extra["key"] == "later":
                print(
                    job[0],
                    job[1],
                    extra["node"]["at"] + 1,
                    row["base"],
                    extra["score"],
                    flush=True,
                )
            gains += extra["score"] - row["base"]
    print("total", len(items), gains)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2)
    p.add_argument("--known", action="store_true")
    p.add_argument("--positions", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
