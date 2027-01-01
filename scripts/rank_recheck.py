"""Search every subsequent ply for changed comparisons in the natural shortlist."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import monotone
from scripts import entry_pairs, rank_late, rank_mine

ev = rank_mine.ev


def play(actor, b, f, h, m, seat):
    branch = entry_pairs.Branch(b, f, h, m, seat)
    while branch.live():
        v = branch.decision()
        dist = rank_mine.probabilities(actor, v)
        branch.step(v.actions[dist.index(max(dist))])
    return branch.result()


@torch.no_grad()
def compare(item):
    g, r, choices = item
    actor = ev.web.player.actor
    b, f, h = g["board"], g["first"], g["events"][: r["at"]]
    if r["side"]:
        b, f, h = [-x for x in b[::-1]], f ^ 1, [list(reverse(e)) for e in h]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    pair = rank_mine.select(actor, v, rank_mine.context(actor, v))
    if (
        not pair
        or not pair["natural"]
        or json.loads(json.dumps(pair)) != {k: r[k] for k in pair}
    ):
        raise ValueError("cannot reproduce natural comparison")
    scores = []
    for m in pair["actions"]:
        a = play(actor, b, f, h, m, 0)
        line, y = play(actor, b, f, h, m, 1)
        if a != (line, y) or ev.arena.result(b, f, h + line) != y:
            raise ValueError("different searched result")
        scores.append(y)
    return {
        "group": r["group"],
        "game": r["game"],
        "side": r["side"],
        "at": r["at"],
        "choices": choices,
        "quick": r["scores"],
        "searched": scores,
    }


def jobs(rows, weights, data):
    for r in rows:
        choices = [rank_late.pick(r, w) for w in weights]
        if r["natural"] and len(set(choices)) > 1:
            yield data[r["group"], r["game"]], r, choices


def run(weights, augmented, pairs, paths, workers):
    models, extra = [json.loads(p.read_text()) for p in (weights, augmented)]
    if models["ridge"] != extra["ridge"]:
        raise ValueError("different control")
    w = [
        monotone.validate(cfg[k], k)[0]
        for cfg, k in ((models, "ridge"), (models, "net"), (extra, "net"))
    ]
    rows = rank_late.load(pairs, rank_mine.controls.PREVIOUS)
    data = {(g["group"], g["game"]): g for g in rank_mine.source(paths, "past")}
    tasks = list(jobs(rows, w, data))
    print("replay", len(tasks), flush=True)
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for r in pool.map(compare, tasks):
            print(json.dumps(r), flush=True)
    print("done", len(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("weights", "augmented", "pairs"):
        p.add_argument(k, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
