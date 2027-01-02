"""Referee-only outcome and bomb use. Always finish policy comparisons before scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import choose195, exit195, once192, open195
from scripts.fresh192 import games


def bomb(r):
    """Follow the designated bomb, even if the other bomb is still alive."""
    board = r["board"].copy()
    at = 52 if r["swapped"] else 57
    if board[at] != 10:
        raise ValueError("missing bomb")
    moved = False
    for p, x, y, z, *_ in r["events"]:
        if x == at or y == at:
            if x == at:
                moved = True
            if z:
                return moved, -board[x if p else y], not p
            at = y
        board[x], board[y] = 0, 0 if z == 3 else board[y] if z == 2 else board[x]
    return moved, None, None


def report(y, baseline, tag):
    y = np.array(y)
    d = (y - np.array(baseline)).reshape(-1, 2)
    draws = np.random.default_rng(195).integers(len(d), size=(10000, len(d)))
    print(
        tag,
        "WDL",
        *(int((y == s).sum()) for s in (1, 0.5, 0)),
        "score",
        y.sum(),
        "change",
        d.mean(),
        "paired CI",
        np.quantile(d[draws].mean(axis=(1, 2)), [0.025, 0.975]),
        "improved",
        int((d > 0).sum()),
        "worse",
        int((d < 0).sum()),
    )


def choices(rows, forecasts):
    if not forecasts or len(rows) != 4 * len(forecasts):
        raise ValueError("wrong forecast count")
    scores = []
    for i, p in enumerate(forecasts):
        a, b, c, d = rows[4 * i : 4 * i + 4]
        if (
            p["block"] != i
            or p["half"] != a["board"][30:]
            or choose195.exchange(p["half"]) != c["board"][30:]
        ):
            raise ValueError("wrong half")
        if p["swap"] != choose195.choose(p["panels"]):
            raise ValueError("changed forecast")
        for old, new in ((a, c), (b, d)):
            if (
                old["board"][30:] != p["half"]
                or new["board"][30:] != c["board"][30:]
                or old["board"][:30] != new["board"][:30]
                or old["first"] != new["first"]
            ):
                raise ValueError("changed opponent or initiative")
            scores.append(
                (old["score"], new["score"], (new if p["swap"] else old)["score"])
            )
    return scores


def opening(rows, forecasts):
    old, new, policy = zip(*choices(rows, forecasts), strict=True)
    report(old, old, "locked")
    report(new, old, "ready")
    report(policy, old, "forecast")
    print("swapped blocks", sum(p["swap"] for p in forecasts))
    for key in (0, 1):
        subset = [r for r in rows if r["swapped"] == key]
        uses = [bomb(r) for r in subset]
        print(
            "bomb",
            key,
            "moved",
            sum(u[0] for u in uses),
            "contact",
            sum(u[1] is not None for u in uses),
            "initiated",
            sum(u[2] is True for u in uses),
            "other ranks",
            Counter(u[1] for u in uses),
        )
    for j, rival in enumerate(open195.RIVALS):
        print(
            rival,
            [
                sum(
                    x[k]
                    for i, x in enumerate(zip(old, new, policy, strict=True))
                    if i // 2 % 3 == j
                )
                for k in range(3)
            ],
        )


def interventions(jobs, results):
    total = 0
    deltas = Counter()
    for (i, r, s, _), t in zip(jobs, results, strict=True):
        if t["seat"] != s:
            raise ValueError("wrong seat")
        b, f, h = games.orient(r["board"], r["first"], r["events"], s)
        y = 1 - r["score"] if s else r["score"]
        line = once192.validate(i, {"board": b, "first": f, "events": h, "score": y}, t)
        if t["entries"]:
            k = t["entries"][0]
            print("intervention", i, s, k + 1, h[k][1:3], line[k][1:3], y, t["score"])
            total += len(t["entries"])
            deltas[t["score"] - y] += 1
    print("interventions", total, "deltas", deltas)


def load(path):
    with path.open() as src:
        return list(map(json.loads, src))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("controls", type=Path)
    p.add_argument("forecasts", type=Path)
    p.add_argument("dynamic", type=Path)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    opening(list(open195.read(a.controls, a.confirm)), load(a.forecasts))
    interventions(exit195.both(a.controls, a.confirm), load(a.dynamic))
