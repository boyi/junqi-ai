"""Independently reproduce both labels in both seats and remask a stratified sample."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import paired_reserve
from scripts import entry_pairs, rank_mine
from scripts.branch_audit import unchanged
from scripts.rank_late import load

ev = rank_mine.ev


def branches(actor, b, f, h, moves, seat):
    pair = [entry_pairs.Branch(b, f, h, m, seat) for m in moves]
    for s in pair:
        for _ in range(2):
            if not s.live():
                break
            v = s.decision()
            dist = rank_mine.probabilities(actor, v)
            s.step(v.actions[dist.index(max(dist))])
    entry_pairs.finish(actor, pair)
    return [s.result() for s in pair]


@torch.no_grad()
def audit(item):
    g, r, masked = item
    base = ev.web.player
    actor = base.actor
    s = r["side"]
    b, f, h = g["board"], g["first"], g["events"][: r["at"]]
    if s:
        b, f, h = [-x for x in b[::-1]], f ^ 1, [list(reverse(e)) for e in h]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    if rank_mine.mobile(v.board, 0) != r["movers"]:
        raise ValueError("wrong mover count")
    pair = rank_mine.select(actor, v, rank_mine.context(actor, v))
    if pair is None or json.loads(json.dumps(pair)) != {k: r[k] for k in pair}:
        raise ValueError("irreproducible pair")
    if masked:
        for army in paired_reserve.sample(actor, base.base.nets, v):
            for args in unchanged(v, army, f, h):
                u = reconstruct(*args)
                if rank_mine.select(actor, u, rank_mine.context(actor, u)) != pair:
                    raise ValueError("changed pair or comparison features")
    a, z = [branches(actor, b, f, h, r["actions"], seat) for seat in (0, 1)]
    if (
        a != z
        or [y for _, y in a] != r["scores"]
        or any(ev.arena.result(b, f, h + line) != y for line, y in a)
    ):
        raise ValueError("changed trajectories or terminal labels")
    return int(masked)


def tasks(rows, paths, part):
    seen = Counter()
    data = {(g["group"], g["game"]): g for g in rank_mine.source(paths, part)}
    for r in rows:
        key = (r["side"], r["movers"])
        seen[key] += 1
        if seen[key] <= 8 or r["natural"]:
            yield data[r["group"], r["game"]], r, seen[key] == 1
    if len(seen) != 10:
        raise ValueError("missing stratum")


def run(part, pairs, paths, workers):
    c = rank_mine.controls
    rows = load(
        pairs, c.PREVIOUS if part == "past" else c.archive.games.GROUPS["train"]
    )
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        masks = 0
        for n, k in enumerate(pool.map(audit, tasks(rows, paths, part)), 1):
            masks += k
            if n % 128 == 0:
                print(n, masks, flush=True)
        print("verified", n, masks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("train", "past"))
    p.add_argument("pairs", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
