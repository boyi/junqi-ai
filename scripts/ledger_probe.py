"""Aggregate forecasts on played moves only. No arm receives the actual next battle."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory
from junqi.models import ledger as model
from junqi.search import ledger, margin, paired_reserve
from junqi.search.tree import Simulation
from scripts.aftermath_rows import masked
from scripts.aftermath_watch import casualties
from scripts.column_games import source
from scripts.paired_reserve_replies import volunteered

CATEGORIES = ("taken", "failed", "traded", "marshal")


def labels(s, line):
    return np.array(casualties(s, line), dtype=float)


@torch.no_grad()
def forecast(base, nets, v, move, policy):
    ledger.check(v)
    if move not in v.actions or not v.history:
        raise ValueError("expected a legal recorded move")
    q = margin.propose(base.actor, v, move)
    if q:
        _, both, x = ledger.simulate(base, nets, v, q, policy=policy)
        sims = both[::2]
        value = np.mean(np.array(x)[-3:, ::2, :], axis=(0, 1))
        accept = ledger.votes(ledger.reduce_pairs(x))[ledger.PRIMARY]
    else:
        sims = []
        worlds = paired_reserve.sample(
            base.actor, base.base.nets, v, count=ledger.COUNT, seed=ledger.SEED
        )
        for b in worlds:
            sim = Simulation(b, v.history)
            if sim.decision() != v:
                raise ValueError("wrong initial observation")
            sim.move(move)
            sims.append(sim)
        x = ledger.continue_lines(policy, nets, sims)
        value = np.mean(x[-3:], axis=(0, 1))
        accept = False
    if len(sims) != ledger.COUNT:
        raise ValueError("incomplete sample")
    return value, [sim.prefix for sim in sims], q is not None, accept


def observe(base, nets, own, f, h, y, policy):
    a = Memory(own, 0, f)
    b = Memory(own[::-1], 1, f ^ 1)
    stats = Counter()
    for t, e in enumerate(h):
        if not e[0] and t >= 8 and a.quiet < 60:
            v = a.decision()
            if b.decision() != v:
                raise ValueError("seat disagreement")
            move = tuple(e[1:3])
            values, branches, offer, take = forecast(base, nets, v, move, policy)
            # Wait until after prediction to inspect battle, response and outcome.
            s = {"own": own, "first": f, "prefix": h[:t]}
            pred = np.mean([labels(s, line) for line in branches], axis=0)
            real = labels(s, h[t : t + 5])
            stats["n"] += 1
            if offer and not stats["offered"]:
                stats["offered"] = 1
                stats["take"] = int(take)
            for name, z in zip(("stock", "combined"), values, strict=True):
                stats[name] += z
                stats[name + "_err"] += (y - z) ** 2
            for name, x, z in zip(CATEGORIES, pred, real, strict=True):
                stats[name] += z
                stats["pred_" + name] += x
            i, j = move
            if 5 <= v.board[i] <= 9 and v.board[j] == -13:
                stats["attacks"] += 1
                for k, name in ((2, "crash"), (3, "trade")):
                    stats[name] += e[3] == k
                    stats["pred_" + name] += sum(
                        line[0][3] == k for line in branches
                    ) / len(branches)
        a.push(e)
        b.push(reverse(e))
    stats["score"] = y
    return stats


def run(folder, archive, machine, student):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    nets = model.load(folder)
    policy = ledger.student(base, student)
    games = (
        (masked(g) for g in source([archive], True, (machine,)))
        if machine
        else volunteered(archive, scored=True)
    )
    items = []
    for g in games:
        items.append(observe(base, nets, *g, policy))
        if machine and not len(items) % 16:
            print(len(items), flush=True)
    c = sum(items, Counter())
    print(
        "games",
        len(items),
        "score",
        c["score"],
        "positions",
        c["n"],
        "first offers",
        c["offered"],
        "accepted",
        c["take"],
    )
    for k in ("stock", "combined"):
        valid = [r for r in items if r["n"]]
        if valid:
            print(
                k,
                *[
                    round(sum(r[key] / r["n"] for r in valid) / len(valid), 5)
                    for key in (k, k + "_err")
                ],
            )
    print("attacks", c["attacks"])
    for k in (*CATEGORIES, "crash", "trade"):
        print(k, round(c["pred_" + k], 3), int(c[k]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--machine", choices=("160", "161", "162"))
    p.add_argument("--student", type=Path)
    run(**vars(p.parse_args()))
