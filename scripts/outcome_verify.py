"""Independent from-opening verification for either search depth."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.search import quiet_tempo as tempo
from junqi.search import quiet_value as search
from scripts import outcome_games as games
from scripts import outcome_search as runner


def verify(job, short=False, contact=False):
    g, r = job
    if (r["group"], r["game"], r["base"]) != (g["group"], g["game"], g["score"]):
        raise ValueError("control mismatch")
    result = {"group": g["group"], "game": g["game"]}
    if "at" not in r:
        return result
    b, f = g["board"], g["first"]
    seen = []
    gate = search.Gate(
        games.ev.web.player.base.nets,
        runner.models["3" if short else "4"],
        "two" if short else "four",
    )

    if contact:
        gate = tempo.Contact(games.ev.web.player.base.nets, runner.models["3"])

    def check(actor, v, q):
        use = gate(actor, v, q)
        seen.append((len(v.history), use))
        return use

    h, y = games.play(b, f, check)
    t = r["at"]
    use = h != g["events"]
    expected = g["events"][:t] + r["suffix"] if use else g["events"]
    if (
        seen != [(t, use)] * 2
        or h != expected
        or y != (r["score"] if use else r["base"])
    ):
        raise ValueError("wrong gate or continuation")
    result.update(at=t, changed=use, score=y)
    return result


def run(source, labels, folder, output, workers, short, contact):
    with (
        source.open() as a,
        labels.open() as b,
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=runner.setup, initargs=(folder,)
        ) as pool,
    ):
        n = changes = 0
        jobs = zip(map(json.loads, a), map(json.loads, b), strict=True)
        for row in pool.map(partial(verify, short=short, contact=contact), jobs):
            n += int("at" in row)
            changes += int(row.get("changed", False))
            print(json.dumps(row), file=out, flush=True)
    print("verified, changed", n, changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "labels", "folder", "output"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--short", action="store_true")
    mode.add_argument("--contact", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
