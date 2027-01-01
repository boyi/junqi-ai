"""Learn two matched terminal effects. Never train on 170 or the independent test."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.models import riposte
from junqi.search import press, tempo_cover
from scripts import cost_trial, press_games
from scripts.replan_eval import summary


def check(g, r, x, alt):
    key = [g[k] for k in cost_trial.KEYS]
    t, m, a = r["decisions"][0]
    if x["key"] != key or (x["t"], x["attack"], x["wait"]) != (t, m, a):
        raise ValueError("different forecast")
    if [alt[k] for k in cost_trial.KEYS[:3]] != key[:3]:
        raise ValueError("different replay")
    v, _, action, _ = press_games.fork(g, r)
    blocked = bool(tempo_cover.hazards(v, action))
    if bool(alt.get("skip")) != blocked or ("features" in x) == blocked:
        raise ValueError("inconsistent exposure")
    if not blocked and (
        not alt["same"]
        or not alt["reached"]
        or alt["t"] != t
        or alt["base"] != g["score"]
        or alt["wait"] != r["score"]
    ):
        raise ValueError("different fork or score")
    return not blocked


def data(split, paths, trial, features, opponent):
    with features.open() as a, opponent.open() as b:
        source = zip(map(json.loads, a), map(json.loads, b), strict=True)
        for g, r, line in press_games.paired(paths, split, trial):
            row = {"key": [g[k] for k in cost_trial.KEYS], "base": g["score"]}
            if line:
                pair = next(source, None)
                if pair is None:
                    raise ValueError("missing intervention")
                x, alt = pair
                if check(g, r, x, alt):
                    row.update(
                        t=x["t"],
                        features=x["features"],
                        wait=r["score"],
                        network=alt["control"],
                        other=alt["trial"],
                    )
            yield row
        if next(source, None) is not None:
            raise ValueError("extra intervention")


def target(row, style):
    if style not in press.STYLES:
        raise ValueError("unknown style")
    a, b = (
        (row["base"], row["wait"])
        if style == "fast"
        else (row["network"], row["other"])
    )
    if a not in (0, 0.5, 1) or b not in (0, 0.5, 1):
        raise ValueError("invalid result")
    return (1 + b - a) / 2


def fit(rows):
    seen = set()
    for r in rows:
        group, n, side, _ = r["key"]
        if group not in press_games.GROUPS["fit"] or (group, n, side) in seen:
            raise ValueError("unseen batch or duplicate game")
        seen.add((group, n, side))
    cases = [r for r in rows if "features" in r]
    weights = {"fields": list(press.FIELDS)}
    for s in press.STYLES:
        weights[s] = riposte.solve(
            [riposte.vector(r["features"][s], press.FIELDS) for r in cases],
            [target(r, s) for r in cases],
        )
    return weights


def choices(scores):
    return {
        "guard": True,
        "search": scores["fast"] >= 0.5,
        "network": scores["tail"] >= 0.5,
        "both": min(scores.values()) >= 0.5,
        "policy": press.delay(scores),
    }


def report(rows, weights):
    active = [r for r in rows if "features" in r]
    if not active:
        raise ValueError("no comparable decisions")
    out = {key: [] for key in ("fast", "tail")}
    for r in active:
        scores = press.estimates(weights, r["features"])
        r["scores"] = scores
        r["choices"] = choices(scores)
        r["choices"]["initiative"] = not press.dominated(r["features"])
        for s in press.STYLES:
            out[s].append((target(r, s) - scores[s]) ** 2)
    print("roles", len(rows), "active", len(active))
    print(
        "opposite signs",
        sum((r["base"] - r["wait"]) * (r["network"] - r["other"]) < 0 for r in active),
    )
    base = [r["base"] for r in rows]
    print(
        "reference",
        Counter(base),
        "network reference",
        Counter(r["network"] for r in active),
    )
    for name in active[0]["choices"]:
        scores = [
            r["wait"] if r.get("choices", {}).get(name) else r["base"] for r in rows
        ]
        net = [r["other"] if r["choices"][name] else r["network"] for r in active]
        print(
            name,
            sum(r["choices"][name] for r in active),
            Counter(scores),
            summary(scores, base, 8),
            "network",
            Counter(net),
            sum(net) - sum(r["network"] for r in active),
        )
    for mode in ("policy", "initiative"):
        print(
            mode,
            "vs guard",
            summary(
                [
                    r["wait"] if r.get("choices", {}).get(mode) else r["base"]
                    for r in rows
                ],
                [r.get("wait", r["base"]) for r in rows],
                8,
            ),
        )
    for s in press.STYLES:
        print(
            s,
            "mse",
            sum(out[s]) / len(active),
            "neutral",
            sum((target(r, s) - 0.5) ** 2 for r in active) / len(active),
        )
    for r in active:
        print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=press_games.GROUPS)
    p.add_argument("model", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("opponent", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    a = p.parse_args()
    rows = list(data(a.split, a.paths, a.trial, a.features, a.opponent))
    if a.split == "fit":
        model = fit(rows)
        with a.model.open("x") as f:
            json.dump(model, f, allow_nan=False)
    else:
        model = json.loads(a.model.read_text())
    report(rows, model)
