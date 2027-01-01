"""Compare forecasts with the public ten-ply sequences, after play only."""

import argparse
import json
from pathlib import Path
from statistics import mean

from junqi.search import press
from scripts import press_fit, press_games


def axes(x):
    return {
        "net": x["contact"] + x["later"],
        "advance": x["advance"],
        "chain": x["chain"],
    }


def observed(h, t):
    return axes(press.activity(h[t : t + press.DEPTH]))


def difference(a, b):
    return {k: b[k] - a[k] for k in a}


def report(rows):
    if not rows:
        raise ValueError("missing observations")
    for key in rows[0]["observed"]:
        actual = [r["observed"][key] for r in rows]
        pred = [r["forecast"][key] for r in rows]
        print(
            key,
            "mean",
            round(mean(actual), 4),
            "forecast",
            round(mean(pred), 4),
            "mae",
            round(mean(abs(x - y) for x, y in zip(pred, actual, strict=True)), 4),
            "neutral",
            round(mean(map(abs, actual)), 4),
        )
    for name in ("veto", "keep"):
        part = [r for r in rows if r["choice"] == name]
        if not part:
            continue
        mean_delta = {
            k: round(mean(r["observed"][k] for r in part), 4)
            for k in part[0]["observed"]
        }
        print(
            name,
            len(part),
            "observed",
            mean_delta,
            "delaying",
            sum(r["delta"] for r in part),
            "all three worse",
            sum(all(x < 0 for x in r["observed"].values()) for r in part),
        )
    for r in rows:
        if r["delta"] < 0 or r["choice"] == "veto":
            print(json.dumps(r, separators=(",", ":")))


def joined(split, paths, trial, features, network):
    with features.open() as a, network.open() as b:
        for (g, r), x, alt in zip(
            press_games.altered(paths, split, trial),
            map(json.loads, a),
            map(json.loads, b),
            strict=True,
        ):
            if not press_fit.check(g, r, x, alt):
                continue
            line = press_games.tempo_report.join(g, r)
            h, t = g["events"], x["t"]
            direct, wait = observed(h, t), observed(line, t)
            yield {
                "key": x["key"],
                "t": t,
                "choice": "veto" if press.dominated(x["features"]) else "keep",
                "delta": r["score"] - g["score"],
                "direct": direct,
                "wait": wait,
                "observed": difference(direct, wait),
                "forecast": axes(x["features"]["fast"]),
                "network": alt["trial"] - alt["control"],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=press_games.GROUPS)
    p.add_argument("trial", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("network", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    a = p.parse_args()
    report(list(joined(a.split, a.paths, a.trial, a.features, a.network)))
