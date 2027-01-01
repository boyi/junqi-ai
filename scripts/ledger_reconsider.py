"""Does withdrawing an officer just before an uncertain attack pay off?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import advance140, ledger, margin, reconsider
from scripts import column_games, ledger_eval, rank_controls
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary

ev = ledger_eval.ev


def first(base, own, f, h):
    a, b = Memory(own, 0, f), Memory(own[::-1], 1, f ^ 1)
    for t, e in enumerate(h):
        if (
            not e[0]
            and t >= 8
            and a.quiet < 60
            and 5 <= a.board[e[1]] <= 9
            and a.board[e[2]] == -13
        ):
            v = a.decision()
            if v != b.decision():
                raise ValueError("different seat")
            q = reconsider.propose(base.actor, v, tuple(e[1:3]))
            if q:
                return t, v, q
        a.push(e)
        b.push(reverse(e))


def compare(agent, nets, v, q, s):
    worlds, sims, x = ledger.simulate(agent.base, nets, v, q)
    delta = ledger.reduce_pairs(x)
    ledger_eval.opposite(agent.actor, nets, s, q, worlds, sims, x)
    guarded = reconsider.Player(agent.base, nets)
    take = reconsider.protect(v, q, delta)
    for i, b in enumerate(worlds):
        for inputs in unchanged(v, b, s["first"], s["prefix"]):
            if i:
                continue
            u = reconstruct(*inputs)
            if reconsider.propose(agent.actor, u, q.old) != q:
                raise ValueError("different proposal")
            raw, z = agent.step(*inputs)
            if rotate(raw, inputs[1]) != q.new or z != margin.State(
                advance140.State(), True
            ):
                raise ValueError("different move or plan")
            actual, state = guarded.step(*inputs)
            if rotate(actual, inputs[1]) != (q.new if take else q.old) or state != z:
                raise ValueError("different protection or plan")
    return delta


@torch.no_grad()
def play(g):
    base = ev.web.player
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    r = {k: g[k] for k in ("group", "game", "score")}
    fork = first(base, own, f, h)
    if not fork:
        return r
    agent = reconsider.Player(base)
    t, v, q = fork
    line, y = rank_controls.play(agent, b, f)
    if line == h:
        if y != g["score"]:
            raise ValueError("different control result")
        return dict(**r, blocked=True)
    if line[:t] != h[:t] or tuple(line[t][1:3]) != q.new:
        raise ValueError("wrong branch")
    s = {"own": own, "first": f, "prefix": h[:t]}
    delta = compare(agent, ledger_eval.models, v, q, s)
    cost = [ledger_eval.exchange(b, f, h[:t], moves[t:]) for moves in (h, line)]
    return dict(
        **r,
        ply=t,
        old=q.old,
        new=q.new,
        risk=q.probability,
        protect=reconsider.protect(v, q, delta),
        delta=delta,
        outcome=h[t][3],
        cost=cost,
        other=y,
        suffix=line[t:],
    )


def report(items):
    base = [r["score"] for r in items]
    pairs = [r for r in items if "other" in r]
    print(
        "base",
        len(items),
        ledger_eval.raid_eval.wdl(base),
        "forks",
        len(pairs),
        "blocked",
        sum(r.get("blocked", False) for r in items),
    )
    if not pairs:
        return
    print(
        "expected crashes",
        sum(r["risk"] for r in pairs),
        "observed",
        sum(r["outcome"] == 2 for r in pairs),
    )
    for mode in ("base", "always", "combined", "veto", "protect"):

        def take(r, mode=mode):
            if mode == "protect":
                return r.get(mode, False)
            return "other" in r and (
                mode == "always" or ledger.votes(r["delta"]).get(mode, False)
            )

        scores = [r["other"] if take(r) else r["score"] for r in items]
        costs = np.array([r["cost"][int(take(r))] for r in pairs])
        print(
            mode,
            sum(take(r) for r in pairs),
            ledger_eval.raid_eval.wdl(scores),
            summary(scores, base, 4),
            "losses",
            costs.sum(0).tolist(),
        )


def run(folder, path, output, group, workers):
    controls = column_games.source([path], True, (group,))
    items = []
    with (
        output.open("x") as dst,
        ProcessPoolExecutor(
            workers, initializer=ledger_eval.setup, initargs=(folder,)
        ) as pool,
    ):
        for r in pool.map(play, controls):
            print(
                json.dumps(r, allow_nan=False, separators=(",", ":")),
                file=dst,
                flush=True,
            )
            items.append(r)
            if len(items) % 16 == 0:
                print(len(items), flush=True)
    report(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "path", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--group", choices=("160", "161", "162"), required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
