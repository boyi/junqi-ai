"""Verify a terminal arena archive and summarize by whole layout, including no-ops."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.deadline_pairs import inputs
from scripts.escort_trial import players as escort_players
from scripts.habit_audit import score
from scripts.mine_flip import worlds
from scripts.route_trial import players
from scripts.search_labels import replay_line


def summary(boards):
    values = np.asarray(boards, dtype=np.float64)
    if (
        values.shape != (len(boards), 4)
        or not len(boards)
        or not np.isin(values, [0, 0.5, 1]).all()
    ):
        raise ValueError("need four valid scores per board")
    # Each unchanged self-play pair contributes exactly two points. Test only
    # nonzero differences, flipping all four scores on one layout together.
    delta = (values.sum(axis=1) * 2 - 4).astype(int).tolist()
    counts = Counter({0: 1})
    for d in delta:
        if d:
            larger = Counter()
            for x, n in counts.items():
                larger[x + d] += n
                larger[x - d] += n
            counts = larger
    critical = abs(sum(delta))
    p = sum(n for x, n in counts.items() if abs(x) >= critical) / sum(counts.values())
    rng = np.random.default_rng(56821)
    units = values.mean(axis=1)
    samples = np.concatenate(
        [rng.choice(units, (500, len(units))).mean(1) for _ in range(60)]
    )
    return {
        "boards": len(boards),
        "games": values.size,
        "wdl": [int((values == s).sum()) for s in (1, 0.5, 0)],
        "score": float(values.mean()),
        "first": float(values[:, [0, 3]].mean()),
        "second": float(values[:, [1, 2]].mean()),
        "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
        "p": p,
    }


def verify(r, x, actor):
    t, p, j = x["t"], x["side"], x["target"]
    if type(t) is not int or not 0 <= t < len(r["events"]) or r["events"][t][0] != p:
        raise ValueError("wrong seat or turn")
    v = decision(r, t)
    m = tuple(x["move"])
    if x["base"] != score(r, p) or m == rotate(r["events"][t][1:3], p):
        raise ValueError("wrong baseline or identical move")
    b = r["initial"] if not p else [-z for z in reversed(r["initial"])]
    replay_line(b, v, m, x["line"])
    if actor is not None:
        dist = probabilities(actor, v)
        if v.actions[dist.index(max(dist))] != m:
            raise ValueError("candidate mismatch")
        for _, u in worlds(v, j, 82142 + t):
            if u != v or probabilities(actor, u) != dist:
                raise ValueError("hidden target changed decision")


def scores(row, output, tag, actor=None):
    if row["key"] != output["key"]:
        raise ValueError("archive order mismatch")
    values = [score(r, p) for p in (0, 1) for r in row["pair"]]
    seen = set()
    for x in output[tag]:
        f, p = x["first"], x["side"]
        if f not in (0, 1) or p not in (0, 1) or (p, f) in seen:
            raise ValueError("duplicate or invalid seat and initiative")
        seen.add((p, f))
        verify(row["pair"][f], x, actor)
        values[p * 2 + f] = x["line"]["score"]
    return values


def report(source, archive, mode, root):
    torch.set_num_threads(1)
    tag = {"082D": "escort", "082Q": "route"}.get(mode, "changes")
    actor = None
    if root is not None and mode == "082D":
        actor = escort_players(root)[1]
    elif root is not None:
        actor = (
            players(root)[1] if mode == "082Q" else load_actor(root / (mode + ".pt"))
        )
    boards = []
    n = 0
    for row, output in zip(inputs(source), records(archive), strict=True):
        boards.append(scores(row, output, tag, actor))
        n += len(output[tag])
    print(mode, "divergences", n, summary(boards))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("mode", choices=["082", "082F", "082Q", "082D"])
    p.add_argument(
        "--root",
        type=Path,
        help="also check probabilities with a mine and a non-mine on the target",
    )
    report(**vars(p.parse_args()))
