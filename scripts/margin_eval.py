"""Counterfactual scores versus search on complete blocks, with masked replays."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, rotate
from junqi.models import margin as model
from junqi.search import margin, paired_reserve
from scripts import margin_fit as fit
from scripts import margin_gamescore as play
from scripts import margin_rows as rows
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary

ev = rows.ev


def setup(weights):
    global agent
    ev.web.setup()
    agent = margin.Player(ev.web.player, model.load(json.loads(weights.read_text())))


@torch.no_grad()
def verify(item):
    g, r = item
    if any(g[k] != r[k] for k in ("group", "game")) or g["score"] != r["base"]:
        raise ValueError("different controls")
    b, f, h = g["board"], g["first"], g["events"]
    if rows.scan.scan(g)["offer"] != r["offer"]:
        raise ValueError("not the first proposal")
    out = {k: r[k] for k in ("group", "game", "base")}
    if not r["offer"]:
        return out
    if r.get("blocked"):
        return dict(**out, blocked=True)
    v, q = rows.unpack(r)
    t = len(v.history)
    prefix = h[:t]
    line = r["suffix"]
    if (
        line[0][:4] != [0, *q.new, 0]
        or ev.arena.result(b, f, prefix + line) != r["other"]
        or [play.lost(v, h[t:]), play.lost(v, line)] != r["liability"]
    ):
        raise ValueError("wrong outcome")
    # No actual board, result, or recorded reply reaches the comparison.
    scores = margin.judge(agent.base, agent.net, v, q)
    own = private_setup(b, 0)
    m, z = agent.step(own, 0, f, prefix)
    expect = q.new if scores["paired"] > model.MARGIN else q.old
    if not z.used or m != expect:
        raise ValueError("wrong move")
    worlds = paired_reserve.sample(
        agent.actor, agent.base.base.nets, v, count=12, seed=15903
    )
    if len(worlds) != 12:
        raise ValueError("missing replacements")
    for i, w in enumerate(worlds):
        for args in unchanged(v, w, f, prefix):
            if not i:
                raw, state = agent.step(*args)
                if (rotate(raw, args[1]), state) != (m, z):
                    raise ValueError("hidden replacement changed move")
    alt = margin.judge(agent.base, agent.net, v, q, seed=15904)
    return dict(
        **out, other=r["other"], liability=r["liability"], scores=scores, alt=alt, ply=t
    )


def report(items):
    base = [r["base"] for r in items]
    pairs = [r for r in items if "scores" in r]

    def wdl(values):
        return [values.count(x) for x in (1, 0.5, 0)]

    print(
        "base",
        wdl(base),
        "pairs",
        len(pairs),
        "blocked",
        sum(r.get("blocked", False) for r in items),
    )
    for mode in ("always", *model.MODES):

        def take(r, field="scores", mode=mode):
            return field in r and (mode == "always" or r[field][mode] > model.MARGIN)

        values = [r["other"] if take(r) else r["base"] for r in items]
        active = [r for r in pairs if take(r)]
        print(
            mode,
            len(active),
            wdl(values),
            summary(values, base, 4),
            "immediate losses",
            [sum(r["liability"][i] for r in active) for i in (0, 1)],
            "changed votes",
            sum(take(r) != take(r, "alt") for r in pairs),
            flush=True,
        )


def run(weights, source, games, output, workers, historical):
    groups = fit.data.TEST if historical else fit.schedule.TEST
    controls = rows.scan.games.source([games], True, groups)
    print("layouts", fit.schedule.layouts(), flush=True)
    items = []
    with (
        source.open() as src,
        output.open("x") as dest,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(weights,)) as pool,
    ):
        jobs = zip(controls, map(json.loads, src), strict=True)
        for r in pool.map(verify, jobs):
            items.append(r)
            print(json.dumps(r, separators=(",", ":")), file=dest, flush=True)
    report(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("games", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--historical", action="store_true")
    p.add_argument("--workers", default=3, type=int)
    run(**vars(p.parse_args()))
