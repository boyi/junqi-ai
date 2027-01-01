"""Run the combined policy from the opening, including both physical seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.search import settle
from scripts import horizon_archive as archive
from scripts import horizon_eval as ev
from scripts import horizon_games as groups


def verify(item):
    g, r = item
    key = (g["group"], g["game"])
    if "at" not in r:
        # games.match has already run the declining player twice. It saw no offer.
        return [*key, None, False, g["score"]]
    gate = settle.Confirmed(ev.runner.ev.web.player.base.nets, ev.runner.models["3"])
    seen = []

    def choose(actor, v, q):
        accept = gate(actor, v, q)
        seen.append((len(v.history), q.old, q.move, accept))
        return accept

    h, y = groups.games.play(g["board"], g["first"], choose)
    at = r["at"]
    changed = h != g["events"]
    old, new = (tuple(r["offer"][k]) for k in ("old", "move"))
    if seen != [(at, old, new, changed)] * 2 or y != r["score" if changed else "base"]:
        raise ValueError("gate, seats or result disagree")
    if h[:at] != g["events"][:at] or tuple(h[at][1:3]) != (new if changed else old):
        raise ValueError("unexpected branch")
    if changed and "suffix" in r and h[at:] != r["suffix"]:
        raise ValueError("different continuation")
    return [*key, at, changed, y]


def run(source, folder, output, workers, cases):
    part = "history" if cases else "fresh"
    rows = archive.validate(part, ev.rows(source))
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=ev.runner.setup, initargs=(folder,)
        ) as pool,
    ):
        jobs = (
            row
            for row in rows
            if not cases or f"{row[0]['group']}-{row[0]['game']}" in cases
        )
        selected = set()
        for row in pool.map(verify, jobs):
            print(json.dumps(row), file=out, flush=True)
            if row[2] is not None:
                selected.add(f"{row[0]}-{row[1]}")
                print(row, flush=True)
        if cases and selected != set(cases):
            raise ValueError("missing selected case")
        print("verified", len(selected))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "folder", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cases", nargs="+")
    run(**vars(p.parse_args()))
