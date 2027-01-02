"""Report target rank calibration separately for chosen and declined attacks."""

import argparse
from math import log
from pathlib import Path
from statistics import mean

from junqi.models.strike import Model
from scripts import strike_rows


def metrics(items):
    n = len(items)
    return {
        "n": n,
        "exact": sum(p.index(max(p)) + 1 == t for p, t in items),
        "nll": round(mean(-log(p[t - 1]) for p, t in items), 5),
        "small_mse": round(mean((sum(p[:6]) - int(t <= 6)) ** 2 for p, t in items), 5),
        "bomb_mse": round(mean((p[9] - int(t == 10)) ** 2 for p, t in items), 5),
        "small_est": round(sum(sum(p[:6]) for p, t in items), 1),
        "small": sum(t <= 6 for p, t in items),
        "bomb_est": round(sum(p[9] for p, t in items), 1),
        "bomb": sum(t == 10 for p, t in items),
        "likely_bomb": sum(p[9] >= 0.75 for p, t in items),
        "right_bomb": sum(p[9] >= 0.75 and t == 10 for p, t in items),
    }


def report(rows, model):
    for section in ("chosen", "other", "both"):
        selected = [
            r
            for r in rows
            if section == "both" or (r["move"][1] == r["j"]) == (section == "chosen")
        ]
        if selected:
            print(section, "base", metrics([(r["p"], r["rank"]) for r in selected]))
            print(
                section,
                "model",
                metrics(
                    [(model.predict((r["x"], r["p"])), r["rank"]) for r in selected]
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=strike_rows.SPLITS)
    p.add_argument("input", type=Path)
    args = p.parse_args()
    report(list(strike_rows.read(args.input, args.split)), Model.load())
