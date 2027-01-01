"""Terminal scores and physical vulnerabilities on complete matched treatments."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup
from scripts import aftermath_watch
from scripts import reexposure_match as trial
from scripts.reexposure_audit import audit
from scripts.replan_eval import summary

MODES = ("base", "once", "mover", "all")


def unpack(g, r):
    for k in ("group", "game", "side", "first"):
        if g[k] != r[k]:
            raise ValueError("different match")
    if g["score"] != r["base"]:
        raise ValueError("different control")
    control = g["events"], g["score"]
    moved = "ply" in r
    double = "again" in r
    if moved != ("once" in r) or moved != ("line" in r) or double != ("tail" in r):
        raise ValueError("incomplete scores")
    if (double and not moved) or (moved and r.get("blocked")):
        raise ValueError("impossible branch")
    if not moved:
        return dict.fromkeys(MODES, control)
    t = r["ply"]
    h = g["events"]
    if not 8 <= t < len(h) or h[t][0] or h[t][3]:
        raise ValueError("incorrect branch point")

    def splice(original, t, events, y):
        if not events or events[0][0] or events[0][3] or events[0] == original[t]:
            raise ValueError("expected a new quiet move")
        line = original[:t] + events
        if trial.ev.arena.result(g["board"], g["first"], line) != y:
            raise ValueError("incorrect terminal score")
        return line, y

    once = splice(h, t, r["line"], r["once"])
    again = once
    if double:
        if len(once[0]) <= t + 2 or once[0][t + 2][3]:
            raise ValueError("missing quiet follow-up")
        again = splice(once[0], t + 2, r["tail"], r["again"])
    return {
        "base": control,
        "once": once,
        "mover": again if r.get("exposed") else once,
        "all": again,
    }


def targets(options, m):
    """Map each victim back to the square it occupied before this quiet move."""
    return {m[0] if j == m[1] else j for _, j in options}


def measure(g, t, h):
    chances = {i: (opts, hit) for i, _, opts, hit in audit(g["board"], g["first"], h)}
    s = {"own": private_setup(g["board"], 0), "first": g["first"], "prefix": h[:t]}
    taken, failed, trades, _ = aftermath_watch.casualties(s, h[t:])
    result = Counter(
        taken=taken,
        failed=failed,
        traded=trades,
        chances=sum(bool(o) for o, _ in chances.values()),
        exploited=sum(hit for _, hit in chances.values()),
    )
    for d in (0, 2):
        options, hit = chances.get(t + d, (set(), False))
        result[f"risk{d}"] = bool(options)
        result[f"punished{d}"] = hit
    return result, targets(chances.get(t, ((), None))[0], h[t][1:3])


def totals(rows, width):
    seen = Counter()
    scores = {k: [] for k in MODES}
    costs = {k: Counter() for k in MODES}
    for g, r in rows:
        paths = unpack(g, r)
        for name, (_, y) in paths.items():
            scores[name].append(y)
        if "ply" not in r:
            seen["blocked"] += bool(r.get("blocked"))
            continue
        t = r["ply"]
        seen["moved"] += 1
        seen["exposed"] += bool(r.get("exposed"))
        seen["again"] += int("again" in r)
        seen["focused"] += int(bool(r.get("exposed")) and "again" in r)
        victims = {}
        for name, (h, y) in paths.items():
            cost, victims[name] = measure(g, t, h)
            costs[name].update(cost)
        a, b = victims["base"], victims["once"]
        seen["cleared"] += int(bool(a) and not b)
        seen["introduced"] += int(not a and bool(b))
        seen["transferred"] += int(bool(a - b and b - a))
        seen["retained"] += int(bool(a & b))
    print(len(scores["base"]), dict(seen))
    for name, ys in scores.items():
        print(
            name, [ys.count(x) for x in (1, 0.5, 0)], summary(ys, scores["base"], width)
        )
        print(dict(costs[name]))
        if name in ("mover", "all"):
            print("vs once", summary(ys, scores["once"], width))
    return seen, scores, costs


def read(path, controls):
    with path.open() as f:
        for (g, _), r in zip(trial.source(controls), map(json.loads, f), strict=True):
            yield g, r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("controls", type=Path, nargs="+")
    args = p.parse_args()
    totals(read(args.path, args.controls), 8 if len(args.controls) == 1 else 4)
