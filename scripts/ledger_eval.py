"""Compare matched candidates from their first divergence. Isolate referee-only labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, rotate
from junqi.models import ledger as model
from junqi.search import advance140, ledger, margin
from scripts import (
    aftermath_rows,
    aftermath_watch,
    column_games,
    entry_pairs,
    margin_rows,
    raid_eval,
)
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary

ev = raid_eval.ev


def setup(folder, student=None):
    global models, policy
    ev.web.setup()
    models = model.load(folder)
    policy = ledger.student(ev.web.player, student)


def opposite(actor, nets, s, q, worlds, sims, snapshots):
    """Independent memories in the opposite physical seats, including early endings."""
    branches = [
        entry_pairs.Branch(b, s["first"], s["prefix"], m, 1)
        for b in worlds
        for m in (q.old, q.new)
    ]
    for d in range(1, ledger.DEPTHS[-1] + 1):
        if d in ledger.DEPTHS:
            pair = ledger.leaves(nets, [a.game for a in branches], 1)
            if pair != snapshots[ledger.DEPTHS.index(d)]:
                raise ValueError("different leaf scores")
        if d == ledger.DEPTHS[-1]:
            break
        live = [a for a in branches if a.live()]
        moves = ledger.choices(actor, [a.decision() for a in live])
        for a, m in zip(live, moves, strict=True):
            a.step(m)
    for a, b in zip(branches, sims, strict=True):
        if tuple(map(tuple, a.line)) != b.prefix or a.live() == b.game.is_terminal():
            raise ValueError("different trajectory")


def audit(base, nets, v, q, s, rollout=None):
    worlds, sims, snapshots = ledger.simulate(base, nets, v, q, policy=rollout)
    delta = ledger.reduce_pairs(snapshots)
    take = ledger.votes(delta)
    opposite(
        base.actor if rollout is None else rollout, nets, s, q, worlds, sims, snapshots
    )
    player = ledger.Player(base, nets, rollout)
    chosen = q.new if take[ledger.PRIMARY] else q.old
    for i, b in enumerate(worlds):
        for args in unchanged(v, b, s["first"], s["prefix"]):
            if i:
                continue
            m, z = player.step(*args)
            if rotate(m, args[1]) != chosen or z != margin.State(
                advance140.State(), True
            ):
                raise ValueError("changed root move or plan")
    _, _, other = ledger.simulate(base, nets, v, q, seed=16202, policy=rollout)
    return {
        "delta": delta,
        "take": take,
        "repeat": ledger.votes(ledger.reduce_pairs(other)),
    }


def exchange(b, f, h, tail):
    """Only after decisions. Read each side's casualties from its own private record."""
    result = []
    for side in (0, 1):
        own = private_setup(b, side)
        s = {
            "own": own[::-1] if side else own,
            "first": f ^ side,
            "prefix": list(map(reverse, h)) if side else h,
        }
        line = list(map(reverse, tail[:5])) if side else tail[:5]
        result.append(aftermath_watch.casualties(s, line))
    return result


@torch.no_grad()
def verify(job):
    g, r = job
    out = raid_eval.record(job)
    if "other" not in out:
        return out
    v, q = margin_rows.unpack(r)
    s = r["offer"]
    estimates = audit(ev.web.player, models, v, q, s, policy)
    # Do not give the policy any of the following evaluation-only information.
    tails = g["events"][out["ply"] :], r["suffix"]
    cost = [exchange(g["board"], g["first"], s["prefix"], line) for line in tails]
    targets = [
        aftermath_rows.labels(v, s, line, y)
        for line, y in zip(tails, (r["base"], r["other"]), strict=True)
    ]
    if [t[1] for t in targets] != out["either"]:
        raise ValueError("loss label mismatch")
    return dict(**out, **estimates, cost=cost, targets=targets)


def report(items):
    base = [r["base"] for r in items]
    pairs = [r for r in items if "take" in r]
    print(
        "base",
        len(base),
        raid_eval.wdl(base),
        "forks",
        len(pairs),
        "blocked",
        sum(r.get("blocked", False) for r in items),
    )
    if not pairs:
        return
    delta = np.array([r["delta"] for r in pairs])
    actual = np.array([r["other"] - r["base"] for r in pairs])
    print("zero MSE", np.mean(actual**2), "depths", ledger.DEPTHS)
    print(
        "stock/full MSE",
        np.mean((delta - actual[:, None, None]) ** 2, 0).round(6).tolist(),
    )
    print(
        "combined MSE",
        np.mean((delta[:, -3:].mean(1) - actual[:, None]) ** 2, 0).round(6).tolist(),
    )
    costs = np.array([r["cost"] for r in pairs])
    target = np.array([r["targets"] for r in pairs])
    for mode in ("base", "always", *pairs[0]["take"]):

        def change(r, k="take", mode=mode):
            return k in r and (mode == "always" or r[k].get(mode, False))

        selected = [int(change(r)) for r in pairs]
        ix = np.arange(len(pairs)), selected
        y = [r["other"] if change(r) else r["base"] for r in items]
        flips = sum(change(r) != change(r, "repeat") for r in pairs)
        print(
            mode,
            sum(selected),
            raid_eval.wdl(y),
            summary(y, base, 4),
            "flips",
            flips,
            "targets",
            target[ix].sum(0)[1:].astype(int).tolist(),
            "losses",
            costs[ix].sum(0).tolist(),
            flush=True,
        )


def run(folder, output, paths, group, workers, student):
    if len(paths) != 2 * len(group) or len(set(group)) != len(group):
        raise ValueError("expected a distinct control and rescue per group")
    items = []
    with (
        output.open("x") as dst,
        ProcessPoolExecutor(
            workers, initializer=setup, initargs=(folder, student)
        ) as pool,
    ):
        for tag, a, b in zip(group, paths[::2], paths[1::2], strict=True):
            controls = column_games.source([a], True, (tag,))
            with b.open() as src:
                for r in pool.map(
                    verify, zip(controls, map(json.loads, src), strict=True)
                ):
                    items.append(r)
                    print(
                        json.dumps(r, separators=(",", ":"), allow_nan=False),
                        file=dst,
                        flush=True,
                    )
            print("verified", tag, len(items), flush=True)
    report(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument(
        "--group", choices=("158", "159", "160", "161", "162"), nargs="+", required=True
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--student", type=Path)
    run(**vars(p.parse_args()))
