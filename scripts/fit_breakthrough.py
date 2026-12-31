"""Fit a small ordering specialist on certified lines missed by short search."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import finish_line, forced_lines
from torch.nn.utils.rnn import pad_sequence

from junqi.envs.game import bucket, reconstruct
from junqi.models import finisher
from junqi.search import breakthrough as bt
from junqi.training.storage import records
from scripts.fit_finisher import objective


def examples(rows, train):
    seen = set()
    for r in rows:
        if set(r) != {"own", "events", "move", "depth"} or bucket(r["own"]) not in (
            range(8) if train else (8,)
        ):
            raise ValueError("incorrect split or fields")
        v = reconstruct([0] * 30 + r["own"], 0, r["events"][0][0], r["events"])
        if v in seen:
            continue
        seen.add(v)
        info = bt.position(v)
        if not info or forced_lines(v.board, info[2], v.quiet, 3)[1]:
            raise ValueError("expected unsolved position")
        proof = bt.search(v, info, [])
        if (
            not proof
            or proof.move != tuple(r["move"])
            or proof.remaining + 1 != r["depth"]
        ):
            raise ValueError("incorrect certificate")
        # Give every possible first move the full budget in isolation.
        # Actions outside this set have unknown value, not a loss label.
        good = torch.tensor(
            [
                finish_line(v.board, info[2], v.quiet, r["depth"], [m], proof.fuel)[0]
                is not None
                for m in v.actions
            ]
        )
        if not good.any():
            raise ValueError("lost proof")
        yield v, info, bt.features(v, info), good, r["depth"]


def fit(data):
    if not data:
        raise ValueError("empty training set")
    x = pad_sequence([row[2] for row in data], batch_first=True)
    goals = pad_sequence([row[3] for row in data], batch_first=True)
    legal = pad_sequence([torch.ones_like(row[3]) for row in data], batch_first=True)
    w = torch.zeros(x.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = objective(x @ w, legal, goals).mean() + 0.002 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


@torch.no_grad()
def evaluate(data, w, old):
    if not data:
        raise ValueError("empty validation set")
    counts = Counter()
    for v, info, x, good, d in data:
        for name, scores in [("113", old(x).flatten()), ("114", x @ w)]:
            order = scores.argsort(descending=True, stable=True)
            counts[name, "first"] += int(good[order[0]])
            counts[name, "top3"] += int(good[order[:3]].any())
        for name, order in [
            ("fixed", []),
            (
                "113",
                [
                    v.actions[i]
                    for i in old(x)
                    .flatten()
                    .argsort(descending=True, stable=True)
                    .tolist()
                ],
            ),
            ("114", bt.priority(v, info, w)),
        ]:
            for cap in (128, 512, 2000, 4000, 12000):
                move, _ = finish_line(v.board, info[2], v.quiet, d, order, cap)
                counts[name, cap] += int(move is not None)
    print("validation", len(data), "at each example's witness depth")
    for name in ("fixed", "113", "114"):
        print(
            name,
            {
                key: counts[name, key]
                for key in (["first", "top3"] if name != "fixed" else [])
                + [128, 512, 2000, 4000, 12000]
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("train", "valid", "original", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    train = list(examples(records(a.train), True))
    weights = fit(train)
    print(
        "train",
        len(train),
        "depths",
        dict(Counter(row[4] for row in train)),
        flush=True,
    )
    with a.out.open("x") as f:
        print(json.dumps(weights.tolist(), allow_nan=False), file=f)
    evaluate(
        list(examples(records(a.valid), False)),
        bt.load(a.out),
        finisher.load(a.original),
    )
