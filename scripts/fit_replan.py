"""Backward policy improvement with out-of-fold decisions on the second turn."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from junqi.envs.game import bucket
from junqi.formation_pool import SPLITS
from junqi.models import regroup
from junqi.models import replan_value as model
from junqi.models.replan import WIDTH
from scripts.continuation_games import halves
from scripts.crossed_pairs import identity


@dataclass
class Data:
    root: torch.Tensor
    reply: torch.Tensor
    available: torch.Tensor
    scores: torch.Tensor
    folds: torch.Tensor


def read(path, split, seen):
    boards = {}
    starts = set()
    roots = []
    replies = []
    scores = []
    folds = []
    available = []
    with path.open() as f:
        for r in map(json.loads, f):
            n, b, p = r["n"], r["board"], r["first"]
            if n not in boards:
                for half in halves(b):
                    key = identity(half)
                    if bucket(half) not in SPLITS[split] or key in seen:
                        raise ValueError("wrong partition or repeated army")
                    seen.add(key)
                boards[n] = b
            if (n, p) in starts or p not in (0, 1) or b != boards[n]:
                raise ValueError("bad opening")
            starts.add((n, p))
            a, c, y = r["root"], r["reply"], r["scores"]
            if (
                len(y) != 3
                or not set(y) <= {0, 0.5, 1}
                or not 2 <= a["t"] < regroup.OPENING
                or a["t"] % 2 != p
                or (c is None and y[1] != y[2])
                or (
                    c is not None
                    and (c["t"] != a["t"] + 2 or c["moves"][0] != a["moves"][0])
                )
            ):
                raise ValueError("bad decision order or result")
            roots.append(a["x"])
            replies.append(c["x"] if c else [[0.0] * WIDTH] * 2)
            available.append(c is not None)
            scores.append(y)
            # The two initiatives stay together. Each block spans all families.
            folds.append((n // 32) % 4)

    def pairs(rows):
        x = torch.tensor(rows, dtype=torch.float32)
        if x.shape != (len(rows), 2, WIDTH) or not x.isfinite().all():
            raise ValueError("invalid comparisons")
        return x

    return Data(
        pairs(roots),
        pairs(replies),
        torch.tensor(available),
        torch.tensor(scores, dtype=torch.float32),
        torch.tensor(folds),
    )


def fit(x, y, seed):
    if not len(y):
        raise ValueError("empty training set")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = model.Score()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(12):
            for batch in torch.randperm(len(y)).split(192):
                loss = (net(x[batch]) - y[batch]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 2.0, error_if_nonfinite=True
                )
                opt.step()
        return {
            k: v.double().round(decimals=7).tolist()
            for k, v in net.state_dict().items()
        }


def targets(d):
    """Never choose an action by comparing realized outcomes of its own two lines."""
    alt = d.scores[:, 1].clone()
    switches = 0
    for i in range(4):
        train = d.available & (d.folds != i)
        held = d.available & (d.folds == i)
        if not held.any():
            continue
        head = model.restore(
            fit(d.reply[train], d.scores[train, 2] - d.scores[train, 1], 12720 + i)
        )
        with torch.no_grad():
            change = head(d.reply[held]) > 0
        alt[held] = torch.where(change, d.scores[held, 2], d.scores[held, 1])
        switches += int(change.sum())
    return alt - d.scores[:, 0], switches


@torch.no_grad()
def report(d, state):
    a = model.restore(state["root"])(d.root) > 0
    b = (model.restore(state["reply"])(d.reply) > 0) & d.available
    x, y, z = d.scores.T
    for key, s in (
        ("original", x),
        ("interrupt", y),
        ("reconsider", torch.where(b, z, y)),
        ("root", torch.where(a, y, x)),
        ("both", torch.where(a, torch.where(b, z, y), x)),
    ):
        print(key, float(s.sum()), int((s > x).sum()), int((s < x).sum()))
    print(
        "offers",
        len(a),
        int(d.available.sum()),
        "changes",
        int(a.sum()),
        int(b.sum()),
        int((a & b).sum()),
    )


def run(train, dev, output):
    torch.set_num_threads(1)
    seen = set()
    d = read(train, "train", seen)
    held = read(dev, "dev", seen)
    y, k = targets(d)
    print("out-of-fold", k, "first", len(y), "reply", int(d.available.sum()))
    b = d.available
    state = {
        "root": fit(d.root, y, 12730),
        "reply": fit(d.reply[b], d.scores[b, 2] - d.scores[b, 1], 12731),
    }
    report(held, state)
    with output.open("x") as f:
        print(json.dumps(state, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("train", "dev", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
