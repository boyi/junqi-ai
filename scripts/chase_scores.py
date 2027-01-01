"""Paired game scores and first disagreements, grouped by opening family."""

import argparse
from collections import Counter
from pathlib import Path

from scripts import chase_trial, cost_trial
from scripts.replan_eval import summary


def paired(paths, attack, folder, names):
    inputs = {"164": attack, **{name: folder / name for name in names}}
    for group in zip(
        *(cost_trial.read(p, paths) for p in inputs.values()), strict=True
    ):
        game, _, _, original, score, _, _ = group[0]
        lines = {"140": (game["events"], game["score"]), "163": (original, score)}
        for name, (g, _, _, h, y, q, z) in zip(inputs, group, strict=True):
            if g != game or h != original or y != score:
                raise ValueError("different reference")
            lines[name] = (q, z)
        yield game, lines


def fork(a, b):
    if a == b:
        return None
    t = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None)
    if t is None or a[t][0] or b[t][0] or a[t][3] or b[t][3]:
        raise ValueError("expected two quiet friendly choices")
    return t


def results(rows):
    scores = {}
    changes = Counter()
    for g, lines in rows:
        if not scores:
            scores = {name: [] for name in lines}
        if set(lines) != set(scores):
            raise ValueError("missing variant")
        for name, (line, y) in lines.items():
            scores[name].append(y)
            for reference in ("140", "164", "one", "adaptive"):
                if reference not in lines or name == reference:
                    continue
                prev, z = lines[reference]
                t = fork(prev, line)
                if t is None:
                    if y != z:
                        raise ValueError("different result on the same line")
                    continue
                changes[name, reference] += 1
                changes[name, reference, g["first"]] += y - z
                if (name == "adaptive" and reference in ("164", "one")) or (
                    name == "majority" and reference == "adaptive"
                ):
                    print(
                        "fork",
                        reference,
                        g["group"],
                        g["game"],
                        g["side"],
                        t + 1,
                        prev[t][1:3],
                        line[t][1:3],
                        z,
                        y,
                    )
    for name, ys in scores.items():
        print(name, "WDL", [ys.count(y) for y in (1, 0.5, 0)], "points", sum(ys))
        for ref in ("140", "164", "one", "adaptive"):
            if ref not in scores or ref == name:
                continue
            print(
                name,
                "vs",
                ref,
                changes[name, ref],
                "first/second",
                [changes[name, ref, f] for f in (0, 1)],
                summary(ys, scores[ref], 8),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attack", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument(
        "--names",
        choices=list(chase_trial.POLICIES),
        nargs="+",
        default=list(chase_trial.POLICIES),
    )
    args = p.parse_args()
    results(paired(**vars(args)))
