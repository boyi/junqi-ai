"""Verify before scoring. The model never gets a board, a reply, or an outcome."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Game

from junqi.envs.game import reconstruct, rotate
from junqi.models import aftermath as model
from junqi.search import advance140, margin, paired_reserve
from junqi.search import aftermath as policy
from scripts import aftermath_rows as dataset
from scripts import column_games, margin_rows, raid_eval
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary


def setup(folder):
    global nets
    dataset.ev.web.setup()
    nets = model.load(folder)


def available(b, f, h, move):
    game = Game(b, f)
    for e in h:
        game.step(tuple(e[1:3]))
    game.step(move)
    return set() if game.is_terminal() else set(map(tuple, game.get_legal_actions()))


def audit(base, v, q, s, models):
    arms, pred = policy.compare(base.actor, models, v, q)
    chosen = {k: model.select(pred, k) for k in model.MODES}
    h, f = s["prefix"], s["first"]
    worlds = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=16103)
    if len(worlds) != 12:
        raise ValueError("missing substitution")
    player = policy.Player(base, models)
    probes = [(s["own"], 0, f, h)]
    for i, b in enumerate(worlds):
        for args in unchanged(v, b, f, h):
            if i in (0, len(worlds) - 1):
                probes.append(args)
        for m, x in zip((q.old, q.new), arms, strict=True):
            if available(b, f, h, m) - set(x.actions):
                raise ValueError("sampled opponent has a missing move")
    for args in probes:
        a, p = policy.compare(base.actor, models, reconstruct(*args), q)
        if p != pred or any(
            x.actions != y.actions
            or x.state != y.state
            or not torch.equal(x.rows, y.rows)
            for x, y in zip(a, arms, strict=True)
        ):
            raise ValueError("changed predictions after substitution")
        raw, z = player.step(*args)
        if rotate(raw, args[1]) != (
            q.new if chosen["reply"] else q.old
        ) or z != margin.State(advance140.State(), True):
            raise ValueError("decision or plan mismatch")
    return arms, pred, chosen


@torch.no_grad()
def verify(job):
    g, r = job
    out = raid_eval.record(job)
    if "other" not in out:
        return out
    v, q = margin_rows.unpack(r)
    s = r["offer"]
    arms, pred, take = audit(dataset.ev.web.player, v, q, s, nets)
    target = []
    for x, p, h, y in zip(
        arms,
        pred,
        (g["events"][out["ply"] :], r["suffix"]),
        (r["base"], r["other"]),
        strict=True,
    ):
        target.append(dataset.labels(v, s, h, y))
        p["top"] = list(x.actions[np.argmax(p["prob"])]) if x.actions else None
        p["observed"] = h[1][1:3] if len(h) > 1 else None
        if p["observed"] is not None:
            p["mass"] = p["prob"][x.actions.index(tuple(p["observed"]))]
        del p["prob"]
    if [t[1] for t in target] != out["either"]:
        raise ValueError("inconsistent losses")
    return dict(**out, target=target, pred=pred, take=take)


def report(items):
    pairs = [r for r in items if "take" in r]
    base = [r["base"] for r in items]
    rescue = [r.get("other", r["base"]) for r in items]
    print(
        "games",
        len(items),
        "base",
        raid_eval.wdl(base),
        "pairs",
        len(pairs),
        "blocked",
        sum(r.get("blocked", False) for r in items),
    )
    if not pairs:
        return
    y = np.array([r["target"] for r in pairs])
    for arm in (0, 1):
        p = [r["pred"][arm] for r in pairs if "mass" in r["pred"][arm]]
        if p:
            print(
                "arm",
                arm,
                len(p),
                "chosen",
                sum(x["observed"] == x["top"] for x in p),
                "NLL",
                round(-np.log([x["mass"] for x in p]).mean(), 5),
            )
    for k in ("static", "uniform", "reply"):
        x = np.array([[p[k] for p in r["pred"]] for r in pairs])
        print(
            k,
            "MSE",
            ((x - y) ** 2).mean((0, 1)).round(5).tolist(),
            "paired",
            ((np.diff(x - y, axis=1)) ** 2).mean((0, 1)).round(5).tolist(),
        )
    print("control", y[:, 0, 1:].sum(0).tolist())
    for mode in ("always", *model.MODES):

        def change(r, mode=mode):
            return "take" in r and (mode == "always" or r["take"][mode])

        values = [r["other"] if change(r) else r["base"] for r in items]
        selected = [int(change(r)) for r in pairs]
        after = y[np.arange(len(pairs)), selected]
        saved = (y[:, 0, 1] - after[:, 1]).tolist()
        print(
            mode,
            sum(selected),
            raid_eval.wdl(values),
            summary(values, base, 4),
            "costs",
            after[:, 1:].sum(0).tolist(),
            "saved/added",
            saved.count(1),
            saved.count(-1),
            "vs rescue",
            summary(values, rescue, 4)["diff"],
            flush=True,
        )


def run(folder, output, paths, workers, group):
    if len(paths) != 2 * len(group) or len(set(group)) != len(group):
        raise ValueError("supply one distinct pair of paths per split")
    items = []
    with (
        output.open("x") as dst,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(folder,)) as pool,
    ):
        for tag, control, rescue in zip(group, paths[::2], paths[1::2], strict=True):
            controls = column_games.source([control], True, (tag,))
            with rescue.open() as src:
                jobs = zip(controls, map(json.loads, src), strict=True)
                for row in pool.map(verify, jobs):
                    items.append(row)
                    print(
                        json.dumps(row, separators=(",", ":"), allow_nan=False),
                        file=dst,
                        flush=True,
                    )
            print("checked", tag, len(items), flush=True)
    report(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", default=3, type=int)
    p.add_argument(
        "--group", choices=("158", "159", "160", "161"), nargs="+", required=True
    )
    run(**vars(p.parse_args()))
