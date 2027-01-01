"""Replay selected reversals in alternative deals consistent with the prefix."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import price as model
from junqi.search import column, paired_reserve, price
from scripts import price_rows as data
from scripts.branch_audit import unchanged

trial = data.trial
ev = trial.ev


def select(net, archive, paths, extra):
    for g, r in data.historical(paths, archive):
        x = trial.chosen(r, "wide")
        if g["group"] not in data.VALID or not x or x["single"] == r["base"]:
            continue
        t, old, new, _ = x["steps"][0]
        own, f, h = private_setup(g["board"], 0), g["first"], g["events"][:t]
        v = reconstruct(own, 0, f, h)
        scores = net.votes(price.contrast(v, tuple(old), tuple(new)))
        first = model.accepts(scores, "agree") and x["single"] < r["base"]
        supplemental = (
            extra
            and not first
            and price.choose(
                price.predict(net, ev.web.player, v, tuple(old), tuple(new)), "reply"
            )
        )
        if (first and not extra) or supplemental:
            for draw in range(12):
                yield g["group"], g["game"], own, f, h, old, new, draw


@torch.no_grad()
def stress(job):
    tag, n, own, f, h, old, new, i = job
    base = ev.web.player
    v = reconstruct(own, 0, f, h)
    b = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=15801)[i]
    list(unchanged(v, b, f, h))
    arms = []
    for agent, action in (
        (base, old),
        (column.Player(base, "wide", follow=False), new),
    ):
        line, y = ev.arena.play(agent, b, f, 0, prefix=h)
        if (
            line[len(h)][1:3] != action
            or ev.arena.play(agent, b, f, 1, prefix=h) != (line, y)
            or ev.arena.result(b, f, line) != y
        ):
            raise ValueError("wrong fork, seat, or score")
        arms.append([y, len(line) - len(h)])
    return [tag, n, len(h) + 1, i, *arms]


def fresh(held, paths):
    """Follow up on the primary model's losses in the independent block."""
    controls = trial.data.source(paths, True, data.TEST)
    with held.open() as stream:
        for g, row in zip(controls, map(json.loads, stream), strict=True):
            if (g["group"], g["game"], g["score"]) != (
                row["group"],
                row["game"],
                row["base"],
            ):
                raise ValueError("different controls")
            if (
                "scores" not in row
                or row["other"] >= row["base"]
                or not price.choose(row["scores"], "adjusted")
            ):
                continue
            own = private_setup(g["board"], 0)
            f, h = g["first"], g["events"][: row["ply"]]
            for draw in range(12):
                yield g["group"], g["game"], own, f, h, row["old"], row["new"], draw


def run(weights, archive, paths, workers, extra, held):
    torch.set_num_threads(1)
    if extra:
        ev.web.setup()
    net = model.load(json.loads(weights.read_text()))
    jobs = fresh(archive, paths) if held else select(net, archive, paths, extra)
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for row in pool.map(stress, jobs):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--extra", action="store_true")
    group.add_argument(
        "--held", action="store_true", help="use price_eval results as archive"
    )
    run(**vars(p.parse_args()))
