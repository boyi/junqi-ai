"""Train on counterfactuals under the belief, without recorded outcomes or hidden lineups."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import margin
from scripts import entry_pairs
from scripts import margin_scan as scan
from scripts.branch_audit import unchanged

ev = scan.ev


def mirror(actor, worlds, q, f, h, sims, scores):
    """Run each complete rollout on a second referee in the opposite seat."""
    arms = [entry_pairs.Branch(b, f, h, m, 1) for b in worlds for m in (q.old, q.new)]
    entry_pairs.finish(actor, arms)
    for arm, s, y in zip(arms, sims, scores, strict=True):
        events, score = arm.result()
        if tuple(map(tuple, events)) != s.prefix or score != y:
            raise ValueError("seat changed continuation")


def unpack(r):
    s = r["offer"]
    v = reconstruct(s["own"], 0, s["first"], s["prefix"])
    return v, margin.Offer(tuple(s["old"]), tuple(s["new"]))


@torch.no_grad()
def build(r, *, force=False):
    if not r["offer"]:
        return r
    s = r["offer"]
    v, q = unpack(r)
    base = ev.web.player
    if not force and margin.propose(base.actor, v, q.old) != q:
        raise ValueError("offer changed")
    batches = []
    for seed in (margin.INPUT_SEED, margin.LABEL_SEED):
        worlds, sims, scores = margin.sample(base, v, q, seed)
        for b in worlds:
            list(unchanged(v, b, s["first"], s["prefix"]))
        if seed == margin.INPUT_SEED:
            x = margin.inputs(base, v, q, sims, scores)
        if r["group"] not in scan.schedule.data.FIT:
            mirror(base.actor, worlds, q, s["first"], s["prefix"], sims, scores)
        batches.append(scores)
    return dict(**r, x=x, draws=batches[0], labels=batches[1])


def run(source, output, workers):
    with (
        source.open() as src,
        output.open("x") as dst,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for n, r in enumerate(pool.map(build, map(json.loads, src)), 1):
            print(json.dumps(r, separators=(",", ":")), file=dst, flush=True)
            if n % 64 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", default=4, type=int)
    run(**vars(p.parse_args()))
