"""Compare short and long predictions on the same openings, without counting them twice."""

import argparse
import json
from pathlib import Path
from statistics import mean

from scripts import early_report as report
from scripts.early_fit import LATER, STEPS
from scripts.replan_eval import summary


def align(short, late, checks):
    active = []
    for a, b in zip(short, late, strict=True):
        if any(
            a.get(k) != b.get(k)
            for k in ("key", "reason", "terminal", "responses", "archived")
        ):
            raise ValueError("different episodes or draws")
        if any(a["scores"][k] != b["scores"][k] for k in ("base", "paired", "bank")):
            raise ValueError("original critic changed")
        if "moves" in a:
            if any(
                a["moves"][k] != b["moves"][k]
                for k in (*report.MOVES, "base", "bank", "paired")
            ):
                raise ValueError("different proposals")
            active.append(a)
    for r, c in zip(active, checks, strict=True):
        if (r["key"], r["moves"]["bank"], r["archived"]) != (
            c["key"],
            tuple(c["bank"]),
            c["archived"],
        ):
            raise ValueError("different standalone choice")
    return len(active)


def quality(rows, k):
    """Keep pre-existing terminal outcomes separate from nonterminal forecasts."""
    totals = []
    errors = []
    for r in rows:
        for pred, y, n in zip(
            r["realized"], r["terminal"], r["remaining"], strict=True
        ):
            totals.append(n <= r["steps"][k])
            if not totals[-1]:
                errors.append(((pred[k] - y) ** 2, (0.5 - y) ** 2))
    visits = len(totals) - sum(totals)
    live = [r for r in rows if min(r["remaining"]) > r["steps"][k]]
    pairs = [
        (
            r["terminal"][1] - r["terminal"][0],
            r["predictions"]["played"][k],
            r["predictions"]["both"][k],
        )
        for r in live
        if r["terminal"][1] != r["terminal"][0]
    ]
    return {
        "ended": sum(totals),
        "open": visits,
        "errors": [mean(x) for x in zip(*errors, strict=True)],
        "decisions": len(pairs),
        "realized": sum((d > 0) == (a > 0) for d, a, b in pairs),
        "simulated": sum((d > 0) == (b > 0) for d, a, b in pairs),
    }


def compare(short, late, checks):
    print("checked", align(short, late, checks))
    for data, steps in ((short, STEPS), (late, LATER)):
        if any(r["steps"] != steps for r in data):
            raise ValueError("wrong opening horizons")
        active = [r for r in data if "moves" in r]
        for i, k in enumerate(steps):
            print(k, quality(active, i))
    print(
        "long vs short",
        summary(
            report.original.scores(late, "both"),
            report.original.scores(short, "both"),
            8,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in (
        "control",
        "trial",
        "model",
        "predictions",
        "later",
        "extended",
        "checked",
    ):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    short = list(report.dataset(a.model, a.control, a.trial, a.predictions))
    late = list(report.dataset(a.later, a.control, a.trial, a.extended))
    with a.checked.open() as f:
        compare(short, late, map(json.loads, f))
