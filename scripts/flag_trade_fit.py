"""Fit on public dual reveals, conditioned on same-square recapture of a commander."""

import argparse
import json
from pathlib import Path

import torch

from junqi.models import riposte
from junqi.search import commander_trade as trade
from scripts import handoff_trial, riposte_audit, riposte_fit
from scripts import reexposure_games as games

VALID = riposte.CHECK + ("168", "169")


def revealed(attack, reply):
    if not reply or attack[3] != 1 or reply[2] != attack[2] or reply[3] != 3:
        return None
    if reply[4] < 0:
        raise ValueError("missing own flag")
    return int(reply[5] >= 0)


@torch.no_grad()
def extract(g):
    h = g["events"]
    rows = []
    for t, v, m in riposte_audit.attacks(g):
        if v.board[m[0]] != 9:
            continue
        x = trade.features(games.ev.web.player.actor.search, v, m)
        y = revealed(h[t], h[t + 1] if t + 1 < len(h) else None)
        if y is not None:
            if not x or (x[0] in (0, 1) and x[0] != y):
                raise ValueError("exchange outside public support")
            rows.append({"t": t, "x": x, "y": y})
    return {"key": [g["group"], g["game"], g["side"]], "rows": rows}


def train(data):
    examples = []
    for g in data:
        if g["key"][0] not in riposte.TRAIN:
            raise ValueError("not a training group")
        examples.extend(r for r in g["rows"] if 0 < r["x"][0] < 1)
    return riposte.solve([r["x"] for r in examples], [r["y"] for r in examples])


def report(model, data):
    rows = [r for g in data for r in g["rows"]]
    uncertain = [r for r in rows if 0 < r["x"][0] < 1]
    print(
        "exchanges",
        len(rows),
        "both flags",
        sum(r["y"] for r in rows),
        "ambiguous",
        len(uncertain),
        "both flags",
        sum(r["y"] for r in uncertain),
    )
    if not uncertain:
        return
    for name, probs in (
        ("mass", [r["x"][0] for r in uncertain]),
        ("fit", [trade.estimate(model, r["x"]) for r in uncertain]),
    ):
        brier = sum((p - r["y"]) ** 2 for p, r in zip(probs, uncertain, strict=True))
        picks = [r["y"] for p, r in zip(probs, uncertain, strict=True) if p >= 0.5]
        print(
            name,
            "brier",
            round(brier / len(uncertain), 6),
            "positive",
            len(picks),
            "hit",
            sum(picks),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    step = p.add_mutually_exclusive_group(required=True)
    step.add_argument("--scan", type=Path, nargs="+")
    step.add_argument("--fit", type=Path)
    step.add_argument("--test", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.scan:
        games.write(a.file, a.workers, extract, handoff_trial.source(a.scan))
    elif a.fit:
        data = list(riposte_fit.read(a.file, riposte.TRAIN + VALID))
        model = train([g for g in data if g["key"][0] in riposte.TRAIN])
        with a.fit.open("x") as f:
            json.dump(model, f, allow_nan=False)
        for tag in (riposte.TRAIN, VALID):
            report(model, [g for g in data if g["key"][0] in tag])
    else:
        report(json.loads(a.test.read_text()), riposte_fit.read(a.file, games.RECHECK))
