"""Each baseline game provides two paired tests. Swap seats to verify, never to score."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from junqi.models.clock207 import read
from junqi.models.flag_signal import draws
from junqi.search import race207 as rule
from scripts import archive204, field207, fresh206
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending


@lru_cache(maxsize=2)
def load(path):
    torch.set_num_threads(1)
    return read(path)


def confirm(v, old, r, b, f, h, nets, auxiliary, gate=False):
    for other in [b, *draws(v, 2, 20700 + len(h))]:
        for args in unchanged(v, other, f, h):
            if (
                rule.proposal(
                    rule.reconstruct(*args), old, nets, auxiliary=auxiliary, gate=gate
                )
                != r
            ):
                raise ValueError("private choice changed across worlds")
    if rule.proposal(
        rule.mirror(v), rule.action(old), nets, auxiliary=auxiliary, gate=gate
    ) != replace(r, move=rule.action(r.move)):
        raise ValueError("asymmetric ranking")


def run(item):
    job, root, mode = item
    key, b, f, h, y = job
    gate = mode == "gate"
    aux = mode in ("joint", "gate")
    nets = load(root / ("joint.pt" if aux else "score.pt"))
    row = {"key": key, "base": y, "score": y}
    for k, v, m in archive204.decisions(b, f, h):
        if rule.proposal(v, m, nets, auxiliary=aux, gate=gate):
            break
    else:
        return row
    row["possible"] = k + 1

    def make():
        return rule.Player(player(), nets, auxiliary=aux, gate=gate), player()

    line, z, left, right = games.verified(b, f, make)
    change = left[0].change
    if change != right[0].change:
        raise ValueError("seat changed intervention")
    if change is None:
        if h != line or z != y:
            raise ValueError("unexplained change")
        return row
    at, old, r = change
    if (
        at < k
        or h[:at] != line[:at]
        or tuple(h[at][1:3]) != old
        or tuple(line[at][1:3]) != r.move
        or r.move == old
    ):
        raise ValueError("incorrect first divergence")
    _, v, _ = next(t for t in archive204.decisions(b, f, h) if t[0] == at)
    confirm(v, old, r, b, f, h[:at], nets, aux, gate=gate)
    print(key, mode, at + 1, old, r.move, y, z, flush=True)
    return dict(
        row,
        ply=at + 1,
        old=old,
        offer=asdict(r),
        score=z,
        tail=line[at:],
        end=ending(b, f, line),
    )


def report(source, path):
    result = Counter()
    scores = Counter()
    blocks = {}
    seen = set()
    possible = 0
    with path.open() as stream:
        for (key, b, f, h, y), r in zip(source, map(json.loads, stream), strict=True):
            n, first, side = key
            if list(key) != r["key"] or key in seen or y != r["base"]:
                raise ValueError("mismatched game")
            seen.add(key)
            possible += int("possible" in r)
            z = r["score"]
            if "ply" in r:
                k = r["ply"] - 1
                line = h[:k] + r["tail"]
                if (
                    r["old"] != h[k][1:3]
                    or line[k][1:3] != r["offer"]["move"]
                    or r["old"] == line[k][1:3]
                    or ending(b, f, line) != r["end"]
                    or games.ev.arena.result(b, f, line) != z
                ):
                    raise ValueError("different outcome")
                result[y, z] += 1
            elif z != y:
                raise ValueError("changed without a move")
            scores[z] += 1
            blocks.setdefault(n, {})[first, side] = z - y
    if not blocks or any(
        set(x) != {(0, 0), (1, 0), (0, 1), (1, 1)} for x in blocks.values()
    ):
        raise ValueError("missing paired test")
    values = np.array([sum(x.values()) / 4 for x in blocks.values()])
    samples = np.random.default_rng(207).choice(values, (10000, len(values))).mean(1)
    print("eligible", possible, "changed", sum(result.values()), result)
    print(
        "scores",
        scores,
        "paired",
        values.mean(),
        "interval",
        np.quantile(samples, [0.025, 0.975]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("mode", choices=("score", "joint"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    data = list((fresh206.read if args.dev else field207.read)(args.source))
    if not args.report:
        games.write(
            args.out, args.workers, run, [(j, args.models, args.mode) for j in data]
        )
    report(data, args.out)
