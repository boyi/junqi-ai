"""Paired estimates by opening, with separate screening of losing decisions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.envs.game import private_setup
from junqi.models.axis_value import Score
from junqi.search import axis
from junqi.search.reflection import flip, reflected
from scripts import audit198, paired200
from scripts.last192 import ending


def pick(a, b, half, f, model):
    if not isinstance(f, int) or f not in (0, 1):
        raise ValueError("bad initiative")
    for select in (axis.right, axis.left, model):
        if select(half, f) == select(flip(half), f):
            raise ValueError("selection depends on external orientation")
    arms = (a, b)
    idx = model(half, f)
    return {
        "native": a,
        "opposite": b,
        "right": arms[axis.right(half, f)],
        "left": arms[axis.left(half, f)],
        "learned": arms[idx],
        "other": arms[not idx],
    }


def verify_inputs(own, f, arm, select):
    """Every actual decision must match the selected, fixed arm even in a mirror."""
    line = arm["events"]
    turn = arm["key"][2]
    fixed = axis.opposite if turn else axis.native
    mirror = reflected(line)
    for k, event in enumerate(line):
        if not event[0]:
            expected = axis.prepare(own, 0, f, line[:k], fixed)
            a = axis.prepare(own, 0, f, line[:k], select)
            b = axis.prepare(flip(own), 0, f, mirror[:k], select)
            if a != expected or a[0] == b[0] or a[1:] != b[1:]:
                raise ValueError("different internal inputs")


def paired(source, model):
    rows = iter(paired200.read(source))
    for n, (key, b, a) in enumerate(rows):
        block, f, change = key
        q = next(rows, None)
        if change or q is None or q[:2] != ((block, f, True), b) or n != 2 * block + f:
            raise ValueError("mispaired trial")
        other = q[2]
        # Both are complete 191 continuations against an identical opponent.
        common = 0
        for m, z in zip(a["events"], other["events"]):
            if m != z:
                if m[0] or z[0]:
                    raise ValueError("opponent changed first")
                break
            common += 1
        else:
            if a["events"] != other["events"]:
                raise ValueError("different terminal ply")
        policies = pick(a, other, b[30:], f, model)
        own = private_setup(b, 0)
        for name, select in (
            ("left", axis.left),
            ("right", axis.right),
            ("learned", model),
        ):
            verify_inputs(own, f, policies[name], select)
        yield block, f, b, common, policies


def interval(delta):
    d = np.asarray(delta, dtype=float)
    if d.ndim != 1 or len(d) == 0 or len(d) % 2:
        raise ValueError("need two initiatives per block")
    blocks = d.reshape(-1, 2).mean(axis=1)
    ids = np.random.default_rng(20042).integers(len(blocks), size=(10000, len(blocks)))
    return np.quantile(blocks[ids].mean(axis=1), [0.025, 0.975])


def audit_side(b, f, r):
    y = r["score"]
    if y != 0:
        return ending(b, f, r["events"]), []
    end, rows = audit198.review(dict(r, board=b, first=f))
    return end, [
        (depth, k, old, lost, len(safe)) for depth, k, old, lost, safe in rows if safe
    ]


def report(source, model, *, audit=False):
    stats = Counter()
    pairs = list(paired(source, model))
    if len(pairs) != 72:
        raise ValueError("need 36 blocks with both initiatives")
    scores = {name: [] for name in pairs[0][-1]}
    for i, f, b, k, arms in pairs:
        if k < len(arms["native"]["events"]):
            stats["diverged"] += 1
            stats["first opportunity"] += int(k == f)
        for name, r in arms.items():
            scores[name].append(r["score"])
            if r["key"][2]:
                stats["flipped", name] += 1
        if audit:
            for arm in ("native", "opposite"):
                r = arms[arm]
                end, gaps = audit_side(b, f, r)
                for name, row in arms.items():
                    if row is r:
                        stats["end", name, end] += 1
                        stats["decision gaps", name] += len(gaps)
                        stats["proved", name] += sum(int(x[3]) for x in gaps)
                        stats["plies", name] += len(r["events"])
                if gaps:
                    print("gap", i + 1, f, arm, len(r["events"]), gaps)
    print(stats)
    for name, v in scores.items():
        print(
            name,
            Counter(v),
            "points",
            sum(v),
            "first",
            sum(v[::2]),
            "second",
            sum(v[1::2]),
        )
    for new, old in [
        ("right", "left"),
        ("right", "native"),
        ("learned", "other"),
        ("learned", "native"),
        ("learned", "right"),
    ]:
        d = np.subtract(scores[new], scores[old])
        print(new, old, Counter(d), round(d.mean(), 4), interval(d).round(4))
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--weights", type=Path, default=Path("configs/axis200.json"))
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    report(a.source, Score(**json.loads(a.weights.read_text())), audit=a.audit)
