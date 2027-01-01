"""Run the frozen policy, verify each fork and all its scores without enemy ranks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import price as model
from junqi.search import paired_reserve, price
from scripts import price_rows as data
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary

trial = data.trial
ev = trial.ev


def setup(weights):
    global net
    ev.web.setup()
    net = model.load(json.loads(weights.read_text()))


class Trace(price.Player):
    def __init__(self):
        super().__init__(ev.web.player, net)
        self.offer = None

    def select(self, v, old, new, scores):
        if self.offer is not None:
            raise ValueError("multiple changes")
        self.offer = (len(v.history), old, new, scores)
        return super().select(v, old, new, scores)


def replay(agent, b, f, prefix=()):
    path, y = ev.arena.play(agent, b, f, 0, prefix=prefix)
    second = Trace() if isinstance(agent, Trace) else agent
    if (
        ev.arena.play(second, b, f, 1, prefix=prefix) != (path, y)
        or ev.arena.result(b, f, path) != y
        or isinstance(agent, Trace)
        and agent.offer != second.offer
    ):
        raise ValueError("different game, score or prediction after rotation")
    return path, y


def audit(g, t, old, new):
    f, h = g["first"], g["events"][:t]
    own = private_setup(g["board"], 0)
    v = reconstruct(own, 0, f, h)
    ref = Trace()
    m, z = ref.step(own, 0, f, h)
    if not ref.offer or ref.offer[:3] != (t, old, new) or not z.used or z.plan:
        raise ValueError("not a first-only fork")
    scores = ref.offer[3]
    base = ev.web.player
    armies = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=15803)
    if len(armies) != 12:
        raise ValueError("missing mask replacements")
    for i, b in enumerate(armies):
        for args in unchanged(v, b, f, h):
            if not i:
                agent = Trace()
                raw, state = agent.step(*args)
                if (rotate(raw, args[1]), state, agent.offer) != (m, z, ref.offer):
                    raise ValueError("replacement changed a move, plan or prediction")
    rerun = price.roll(net, base, v, old, new, seed=15804)
    return scores, len(set(map(tuple, armies))), sum(rerun) / len(rerun)


def fresh(g):
    b, f, h = g["board"], g["first"], g["events"]
    candidates = trial.screen(private_setup(b, 0), f, h)
    turns = [r["at"] for r in candidates if r["choice"] and r["choice"]["moves"]]
    if not turns:
        return
    agent = Trace()
    line, y = replay(agent, b, f)
    if not agent.offer:
        if line != h:
            raise ValueError("unexpected change")
        return
    t, old, new, scores = agent.offer
    if t not in turns or old != tuple(h[t][1:3]) or line[:t] != h[:t] or new == old:
        raise ValueError("unexpected first intervention")
    if not price.choose(scores, agent.mode):
        if line != h or y != g["score"]:
            raise ValueError("rejection changed the game")
        # At this fork both the incoming and outgoing 140 states are empty.
        # Play the declined alternative under the unchanged 140 continuation.
        line, y = replay(ev.web.player, b, f, h[:t] + [[0, *new, 0, -1, -1]])
    if line[t][:4] != [0, *new, 0]:
        raise ValueError("wrong alternative")
    return t, old, new, y, scores


@torch.no_grad()
def compare(item):
    g, archive = item
    r = {"group": g["group"], "game": g["game"], "base": g["score"]}
    if archive is None:
        x = fresh(g)
        if not x:
            return r
        t, a, b, y, reference = x
    else:
        # The archive has already been replayed from the opening in both seats.
        pair = data.record(item)["pair"]
        if not pair:
            return r
        t, a, b, y, reference = (
            pair["ply"],
            tuple(pair["old"]),
            tuple(pair["new"]),
            pair["score"],
            None,
        )
    scores, count, alt = audit(g, t, a, b)
    if reference is not None and scores != reference:
        raise ValueError("full-game prediction differs")
    r.update(ply=t, old=a, new=b, other=y, scores=scores, distinct=count, alt=alt)
    return r


def report(rows, groups):
    for r, (g, n, _, _) in zip(
        rows, trial.data.archive.prev.schedule(groups), strict=True
    ):
        if (r["group"], r["game"]) != (g, n):
            raise ValueError("lost or duplicated game")
    base = [r["base"] for r in rows]
    pairs = [r for r in rows if "scores" in r]
    print(
        "games",
        len(rows),
        "forks",
        len(pairs),
        "distinct",
        sum(r["distinct"] for r in pairs),
    )
    print(
        "changed reply votes",
        sum(
            (r["alt"] > model.MARGIN) != price.choose(r["scores"], "reply")
            for r in pairs
        ),
    )
    for mode in ("wide", *price.MODES):
        picked = [
            "scores" in r and (mode == "wide" or price.choose(r["scores"], mode))
            for r in rows
        ]
        labels = [
            r["other"] if take else r["base"]
            for take, r in zip(picked, rows, strict=True)
        ]
        print(
            mode,
            sum(picked),
            [labels.count(x) for x in (1, 0.5, 0)],
            summary(labels, base, 4),
        )


def run(weights, output, paths, workers, archive):
    if archive:
        items = (
            (g, r)
            for g, r in data.historical(paths, archive)
            if g["group"] in data.VALID
        )
        groups = data.VALID
    else:
        groups = data.TEST
        items = ((g, None) for g in trial.data.source(paths, True, groups))
    print("layouts", data.layouts(), flush=True)
    results = []
    with (
        output.open("x") as dst,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(weights,)) as pool,
    ):
        for x in pool.map(compare, items):
            results.append(x)
            print(json.dumps(x, separators=(",", ":")), file=dst, flush=True)
    report(results, groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
