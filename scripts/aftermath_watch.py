"""Run the continuing alert policy from the opening against searched 061."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import advance140, margin, paired_reserve
from junqi.search import aftermath_watch as watch
from scripts import aftermath_eval as trial
from scripts import column_games, rank_controls
from scripts.branch_audit import unchanged
from scripts.margin_gamescore import lost
from scripts.raid_eval import wdl
from scripts.replan_eval import summary

ev = trial.dataset.ev


def first(actor, nets, s, h):
    own, f = s["own"], s["first"]
    a, b = Memory(own, 0, f), Memory(own[::-1], 1, f ^ 1)
    for i, e in enumerate(h):
        if not e[0] and i >= 8 and not a.board[e[2]]:
            v = a.decision()
            if b.decision() != v:
                raise ValueError("different seat")
            m = tuple(e[1:3])
            alert = watch.choose(actor, nets, v, m)
            if alert:
                return i, v, m, alert
        a.push(e)
        b.push(reverse(e))


def check(agent, v, m, alert, f, h):
    worlds = paired_reserve.sample(
        agent.actor, agent.base.base.nets, v, count=12, seed=16104
    )
    if len(worlds) != 12:
        raise ValueError("incomplete sample")
    for i, w in enumerate(worlds):
        for args in unchanged(v, w, f, h):
            if i:
                continue
            if watch.choose(agent.actor, agent.nets, reconstruct(*args), m) != alert:
                raise ValueError("alert changed under replacement")
            raw, z = agent.step(*args)
            if rotate(raw, args[1]) != alert.move or z != margin.State(
                advance140.State(), True
            ):
                raise ValueError("move or state changed")


def drops(s, h):
    a = Memory(s["own"], 0, s["first"])
    n = 0
    for t, e in enumerate(h):
        if not e[0] and not e[3]:
            n += lost(a.decision(), h[t : t + 3])
        a.push(e)
    return n


def casualties(s, suffix):
    """Own casualties over five plies, including failed attacks and trades."""
    a = Memory(s["own"], 0, s["first"])
    for event in s["prefix"]:
        a.push(event)
    taken = failed = traded = marshals = 0
    for e in suffix[:5]:
        a.push(e)
        opponent, _, _, result, rank, *_ = a.history[-1]
        if not 5 <= rank <= 9:
            continue
        if result == 3:
            traded += 1
        elif opponent and result == 1:
            taken += 1
        elif not opponent and result == 2:
            failed += 1
        else:
            continue
        marshals += rank == 9
    return taken, failed, traded, marshals


@torch.no_grad()
def play(g, *, strict=False):
    b, f, h = g["board"], g["first"], g["events"]
    s = {"own": private_setup(b, 0), "first": f}
    agent = watch.Watch(ev.web.player, trial.nets, strict=strict)
    key = {k: g[k] for k in ("group", "game", "score")}
    key["drops"] = drops(s, h)
    fork = first(agent.actor, trial.nets, s, h)
    if not fork:
        return key
    t, v, m, alert = fork
    veto = strict and not watch.backed(agent.actor, v, m, alert.move)
    line, y = rank_controls.play(agent, b, f)
    if veto:
        if line != h or y != g["score"]:
            raise ValueError("veto did not preserve control")
        return dict(**key, veto=True)
    if line == h:
        return dict(**key, blocked=True)
    s["prefix"] = h[:t]
    if line[:t] != h[:t] or tuple(line[t][1:3]) != alert.move:
        raise ValueError("wrong fork")
    check(agent, v, m, alert, f, h[:t])
    target = [
        trial.dataset.labels(v, s, l[t:], value)
        for l, value in ((h, g["score"]), (line, y))
    ]
    return dict(
        **key,
        ply=t,
        alert=asdict(alert),
        target=target,
        losses=[casualties(s, branch[t:]) for branch in (h, line)],
        other=y,
        suffix=line[t:],
        later=drops(s, line),
    )


def report(items):
    selected = [r for r in items if "other" in r]
    a = [r["score"] for r in items]
    b = [r.get("other", r["score"]) for r in items]
    print(
        "n",
        len(items),
        "base",
        wdl(a),
        "changed",
        len(selected),
        "veto",
        sum(x.get("veto", False) for x in items),
        "blocked",
        sum(x.get("blocked", False) for x in items),
    )
    print(
        "watch",
        wdl(b),
        summary(b, a, 4),
        "quiet drops",
        sum(x["drops"] for x in items),
        sum(x.get("later", x["drops"]) for x in items),
    )
    for j, name in enumerate(("taken", "failed", "traded", "marshal")):
        print(name, [sum(r["losses"][i][j] for r in selected) for i in range(2)])
    for j, name in enumerate(("loss", "home", "away"), 1):
        delta = [
            int(r["target"][0][j]) - int(r["target"][1][j]) if "target" in r else 0
            for r in items
        ]
        print(
            name,
            [sum(x["target"][i][j] for x in selected) for i in range(2)],
            "removed/added",
            delta.count(1),
            delta.count(-1),
            summary(delta, [0] * len(items), 4)["ci"],
        )


def run(folder, path, output, group, workers, backed):
    controls = column_games.source([path], True, (group,))
    items = []
    with (
        output.open("x") as dst,
        ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(folder,)
        ) as pool,
    ):
        for r in pool.map(partial(play, strict=backed), controls):
            items.append(r)
            print(
                json.dumps(r, separators=(",", ":"), allow_nan=False),
                file=dst,
                flush=True,
            )
            if not len(items) % 16:
                print(len(items), flush=True)
    report(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "path", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--group", choices=("160", "161"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--backed", action="store_true")
    run(**vars(p.parse_args()))
