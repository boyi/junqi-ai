"""Time and audit competing policies before any referee-scored branch."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import flag_tempo as tempo
from scripts import flag_signal_narrow as narrow
from scripts import flag_tempo_positions as positions
from scripts import save_trial
from scripts.flag_location_rows import games


def compare(item, *, models):
    g, row = item
    old = tuple(row["old"])
    f = row["key"][3]
    v = reconstruct(private_setup(g["board"], 0), 0, f, g["prefix"])
    actor = games.ev.web.player.actor
    lite, full = models
    start = perf_counter()
    pred = tempo.forecast(actor, lite, v, old)
    middle = perf_counter()
    plan = narrow.probe(actor, full, v, old)
    stop = perf_counter()
    result = dict(row, ply=len(v.history), seconds=[middle - start, stop - middle])
    if plan:
        result["rollout"] = plan["new"]
    if pred:
        result.update(switch=pred.move, layout=pred.layout, replies=pred.replies)
        if pred.agree:
            result["direct"] = pred.move
    if plan or pred:
        for args in positions.audit(v, g, row):
            player = tempo.Player(save_trial.incumbent(), lite)
            m, _ = player.step(*args, None)
            if rotate(m, args[1]) != result.get("direct", old):
                raise ValueError("new action changed after seat or HQ swap")
    return result


def inputs(path, reference):
    with reference.open() as src:
        for g, r in zip(positions.positions(path), map(json.loads, src), strict=True):
            if g["key"] != r["key"]:
                raise ValueError("wrong root")
            if r["idle"] and r["old"][1] not in (1, 3):
                yield g, r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("games", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    lite = tempo.load(".")
    full = narrow.guard.load(), lite[1]
    games.write(
        a.output,
        a.workers,
        partial(compare, models=(lite, full)),
        inputs(a.games, a.reference),
    )
