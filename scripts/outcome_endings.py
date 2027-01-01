"""Score the matched positions in the 150 replay without exposing the reference lines."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.models import quiet_outcome as value
from junqi.search import quiet_value as search
from scripts import outcome_search as runner
from scripts import paired_reserve_deep as deep


def reference(own, first, h, row):
    m = Memory(own, 0, first)
    for e in h + row["line"][:5]:
        m.push(e)
    if len(row["line"]) <= 5:
        return row["score"]
    return value.vector(m.board, tuple(m.history), m.quiet)


def read(source, pairs, draws, full):
    table = {}
    for item in map(json.loads, draws.read_text().splitlines()):
        key = item["group"], item["game"]
        if key in deep.CASES:
            if key in table:
                raise ValueError("duplicate game")
            table[key] = item
    base = deep.ev.web.player
    encode = lru_cache(maxsize=64)(value.vector)
    with full.open() as f:
        for args, r in zip(deep.jobs(source, pairs), map(json.loads, f), strict=True):
            key, i, b, first, h, q = args
            if (r["group"], r["game"], r["sample"], r["at"]) != (*key, i, len(h)):
                raise ValueError("wrong example")
            if i == 0:
                step = search.paired.policy(base.actor)
            own = private_setup(b, 0)
            v = reconstruct(own, 0, first, h)
            for j, k in enumerate(("old", "new")):
                events, leaves = search.line(step, encode, v, q, b, bool(j))
                runner.mirror(first, h, q)(step, b, j, events, leaves)
                # Only after both leaf features are fixed, open the reference branch.
                row = r[k]
                line = row["line"]
                y = row["score"]
                if (
                    list(events[0][1:3]) != line[0][1:3]
                    or deep.ev.arena.result(b, first, h + line) != y
                ):
                    raise ValueError("mismatched game")
                direct = value.direct(v, q.move if j else q.old)
                actual = reference(own, first, h, row)
                same = tuple(map(tuple, line[:5])) == events
                if same and actual != leaves[-1]:
                    raise ValueError("different critic inputs")
                yield y, same, (table[key]["searched"][i][j], direct, *leaves, actual)


def estimate(model, rows):
    queries = list(dict.fromkeys(r for r in rows if isinstance(r, tuple)))
    mapping = {0.0: [1.0, 0.0, 0.0], 0.5: [0.0, 1.0, 0.0], 1.0: [0.0, 0.0, 1.0]}
    if queries:
        mapping.update(
            zip(queries, value.predict(model, queries).tolist(), strict=True)
        )
    return np.asarray([mapping[r] for r in rows])


@torch.no_grad()
def run(source, pairs, draws, full, folder):
    runner.setup(folder)
    y, match, leaves = zip(*read(source, pairs, draws, full), strict=True)
    actual = np.eye(3)[(np.asarray(y) * 2).astype(int)]
    if len(y) != 72:
        raise ValueError("incomplete set")
    print("outcomes", actual.sum(0), "matched", sum(match))
    for name, nets in runner.models.items():
        for kind, rows in zip(
            ("prior-tail", "direct", "two", "four", "actual-prefix"),
            zip(*leaves, strict=True),
            strict=True,
        ):
            p = estimate(nets, rows)
            error = (p - actual) ** 2
            print(
                name,
                kind,
                "draws",
                p[:, 1].sum().round(3),
                "top",
                np.sum(p.argmax(1) == 1),
                "correct draws",
                np.sum((p.argmax(1) == 1) & (actual[:, 1] == 1)),
                "draw and full Brier",
                error[:, 1].mean().round(4),
                error.sum(1).mean().round(4),
                "per-case gain",
                np.diff((p @ np.array([0.0, 0.5, 1.0])).reshape(3, 12, 2), axis=2)
                .sum((1, 2))
                .round(3),
                "per-case draws",
                p[:, 1].reshape(3, -1).sum(1).round(3),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "pairs", "draws", "full", "folder"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
