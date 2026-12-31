"""Compare proof discovery without preselecting positions solvable by one order."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import forced_lines

from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.models import finisher
from junqi.search import breakthrough as bt
from junqi.search.sampling import opening
from junqi.training.storage import records


def positions(row):
    b = row["initial"]
    if row["players"] not in (["fast", "fast"], ["control", "control"]) or any(
        bucket(h) != 8 for h in (b[30:], [-x for x in b[:30][::-1]])
    ):
        raise ValueError("expected validation self-play")
    replay(row)
    players = [Memory(private_setup(b, p), p, row["first"]) for p in (0, 1)]
    for e in row["events"]:
        a = players[e[0]]
        if bt.eligible(a.board):
            v = a.decision()
            info = bt.position(v)
            if (
                info
                and len(v.actions) > 1
                and not forced_lines(v.board, info[2], v.quiet, 3)[1]
            ):
                yield v, info
        for m in players:
            m.push(e)


@torch.no_grad()
def outcomes(v, info, old, weights):
    # Both rankers get only the same public features. Even a line found
    # by just one ranker counts, without using its outcome to pick inputs.
    scores = old(bt.features(v, info)).flatten()
    order = [
        v.actions[i] for i in scores.argsort(descending=True, stable=True).tolist()
    ]
    learned = bt.priority(v, info, weights)
    cost = []
    prior = bt.search(v, info, learned, usage=cost)
    total = []
    retry = bt.search(v, info, learned, retry=True, usage=total)
    fixed = bt.search(v, info, [])
    if retry != (prior or fixed):
        raise ValueError("missing or changed proof")
    found = tuple(
        p is not None for p in (fixed, bt.search(v, info, order), prior, retry)
    )
    return found, sum(cost), sum(total)


def run(files, original, model):
    torch.set_num_threads(1)
    old = finisher.load(original)
    weights = bt.load(model)
    counts = Counter()
    openings = [set() for _ in range(4)]
    live = Counter()
    cost = total = 0
    games = 0
    for f in files:
        for r in records(f):
            games += 1
            for v, info in positions(r):
                result, first, second = outcomes(v, info, old, weights)
                if bt.opportunity(v):
                    live[result] += 1
                    cost += first
                    total += second
                counts[result] += 1
                for i, won in enumerate(result):
                    if won:
                        openings[i].add(tuple(opening(v)))
    if not counts:
        raise ValueError("no eligible positions")
    print("games", games, "decisions", sum(counts.values()))
    for i, name in enumerate(("fixed", "113", "114", "114B")):
        print(
            name,
            sum(n for k, n in counts.items() if k[i]),
            "distinct private openings",
            len(openings[i]),
        )
    print(
        "with extra-search eligibility",
        sum(live.values()),
        [sum(n for k, n in live.items() if k[i]) for i in range(4)],
        "cost",
        cost,
        total,
    )
    for key, n in sorted(counts.items()):
        print("".join(str(int(x)) for x in key), n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    run(**vars(p.parse_args()))
