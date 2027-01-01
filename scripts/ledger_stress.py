"""Reopen a public example *after* the observed reply, then change the entire hidden army."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import paired_reserve, reconsider
from scripts import ledger_eval
from scripts.branch_audit import unchanged

ev = ledger_eval.ev


def case(number):
    p = Path(__file__).resolve().parents[1] / "tests/aftermath_gaps.json"
    s = json.loads(p.read_text())[str(number)]
    h = s["prefix"] + s["new"][:2]
    v = reconstruct([0] * 30 + s["own"], 0, s["first"], h)
    return v, tuple(s["new"][2][1:3]), s["first"], h


def both(base, v, offer, b, f, h):
    list(unchanged(v, b, f, h))
    result = []
    for player, m in ((base, offer.old), (reconsider.Player(base), offer.new)):
        line, y = ev.arena.play(player, b, f, 0, prefix=h)
        if (
            tuple(line[len(h)][1:3]) != m
            or ev.arena.play(player, b, f, 1, prefix=h) != (line, y)
            or ev.arena.result(b, f, line) != y
        ):
            raise ValueError("inconsistent move, seat or result")
        suffix = line[len(h) :]
        result.append(
            {
                "score": y,
                "cost": ledger_eval.exchange(b, f, h, suffix),
                "moves": suffix[:5],
                "length": len(suffix),
            }
        )
    return result


@torch.no_grad()
def run(k):
    base = ev.web.player
    v, m, f, h = case(33)
    offer = reconsider.propose(base.actor, v, m)
    if not offer or offer.new != (34, 39):
        raise ValueError("expected the officer retreat")
    b = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=16204)[k]
    return both(base, v, offer, b, f, h)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    with (
        args.output.open("x") as dst,
        ProcessPoolExecutor(args.workers, initializer=ev.web.setup) as pool,
    ):
        results = []
        for i, r in enumerate(pool.map(run, range(12)), 1):
            print(json.dumps(r), file=dst, flush=True)
            results.append(r)
            print(i, flush=True)
    for arm in zip(*results, strict=True):
        print(
            "score",
            sum(x["score"] for x in arm),
            "failed",
            sum(x["cost"][0][1] for x in arm),
        )
