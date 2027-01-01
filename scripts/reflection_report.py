"""Score the full paired schedule. Referee ranks are used only after both games."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

from junqi._engine import Game

from junqi.search import opening_vote as vote
from junqi.search.reflection import flip
from scripts import cost_trial, reflection_probe
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary

MODES = ("base", *vote.MODES)
HISTORY = ("167", "167b", "168", "169", "170", "171")


def front(half):
    a = tuple(half[:10])
    return min(a, flip(a))


def past():
    return {
        front(half)
        for _, _, b, _ in games.schedule(HISTORY)
        for half in (b[30:], games.flip(b)[30:])
    }


def losses(ours, theirs, result, away):
    # Perspective of the candidate. Never expose the referee's labels in a decision.
    if not result or result == 4:
        return Counter()
    d = Counter()
    removed = result in (1, 3) if away else result in (2, 3)
    captured = result in (2, 3) if away else result in (1, 3)
    d["net"] = int(captured) - int(removed)
    if ours == 10 and theirs <= 6 and result == 3:
        d["bomb"] = 1
    if 7 <= ours <= 9 and removed:
        d["officer"] = 1
        if theirs == 10:
            d["bombed"] = 1
    return d


def exchanges(g, h):
    game = Game(g["board"], g["first"])
    metrics = Counter()
    start = g["first"]
    for k, e in enumerate(h[: start + 8]):
        s, i, j, c, *_ = e
        if k >= start and c:
            board = game.get_global_state()[0]
            a, b = (j, i) if s else (i, j)
            metrics.update(losses(board[a], -board[b], c, s))
        if game.step((i, j)) != e:
            raise ValueError("wrong public event")
    return dict(metrics)


def stages(row):
    return vote.Stages(**{k: tuple(v) for k, v in row.items()})


def decode(r):
    q = r["offer"]
    a, b = stages(q["left"]), stages(q["right"])
    pair = tuple(q["leader"]), tuple(q["revision"])
    gains = r["gains"]
    if (
        pair != vote.common(a, b)
        or tuple(r["old"]) != a.contact
        or len(gains) != 2
        or any(
            len(u) != 2 or any(not isfinite(x) or abs(x) > 1 for x in u) for u in gains
        )
    ):
        raise ValueError("inconsistent alternatives")
    picked = pair[int(vote.prefer(gains))]
    moves = {
        "base": a.contact,
        "leader": pair[0],
        "revision": pair[1],
        "paired": picked,
    }
    if r["played"] not in vote.MODES or moves[r["played"]] != b.contact:
        raise ValueError("wrong live mode")
    return moves, reflection_probe.divergence(a, b)


def audit(g, r, history):
    key = [g[k] for k in cost_trial.KEYS]
    f, h, y = g["first"], g["events"], g["score"]
    if r["key"] != key or r["prefix"] != h[:f] or h[f][:3] != [0, *r["old"]]:
        raise ValueError("different control opening")
    row = {
        "key": key,
        "seen": front(g["board"][30:]) in history,
        "reason": r["reason"],
        "seconds": r["seconds"],
        "scores": dict.fromkeys(MODES, y),
    }
    if r["reason"] != "offer":
        if any(k in r for k in ("line", "offer", "score", "played", "gains")) or r[
            "reason"
        ] not in {"plan", "agree", "other", "split", "third", "unsafe"}:
            raise ValueError("unexplained change")
        return row
    moves, stage = decode(r)
    path = r["line"]
    other = moves[r["played"]]
    if (
        path[:f] != h[:f]
        or path[f][:3] != [0, *other]
        or games.ev.arena.result(g["board"], f, path) != r["score"]
    ):
        raise ValueError("different counterfactual")
    row["scores"] = {name: r["score"] if a == other else y for name, a in moves.items()}
    before, after = exchanges(g, h), exchanges(g, path)
    row["metrics"] = {
        name: after if a == other else before for name, a in moves.items()
    }
    row.update(stage=stage, moves=moves, played=r["played"], gains=r["gains"])
    return row


def source(path):
    for g in games.stream(path):
        if g["group"] != "172":
            raise ValueError("need the fresh test batch")
        for s in (0, 1):
            yield match.role(g, s)


def dataset(path, trial):
    history = past()
    with trial.open() as stream:
        for g, r in zip(source(path), map(json.loads, stream), strict=True):
            yield audit(g, r, history)


def scores(rows, name):
    return [r["scores"][name] for r in rows]


def difference(rows, name, ref):
    return sum(scores(rows, name)) - sum(scores(rows, ref))


def direction(row):
    """Do both views prefer the same move, and did pooling pick the higher score?"""
    left, right = row["gains"]
    agree = vote.prefer((left,)) == vote.prefer((right,))
    s = row["scores"]
    other = "leader" if vote.prefer((left, right)) else "revision"
    delta = s["paired"] - s[other]
    return agree, "tie" if not delta else "better" if delta > 0 else "worse"


def report(rows):
    active = [r for r in rows if "moves" in r]
    print("roles", len(rows), Counter(r["reason"] for r in rows))
    print("stage", Counter(r["stage"] for r in active))
    print("live", Counter(r["played"] for r in active))
    print("prediction", Counter(direction(r) for r in active))
    if active:
        print(
            "median CPU",
            median(r["seconds"][0] for r in rows),
            median(r["seconds"][1] for r in active),
        )
    for name in MODES:
        metrics = Counter()
        for r in active:
            metrics.update(r["metrics"][name])
        print(
            name,
            Counter(scores(rows, name)),
            sum(r["moves"][name] != r["moves"]["base"] for r in active),
            summary(scores(rows, name), scores(rows, "base"), 8),
            dict(metrics),
        )
    for name in ("revision", "paired"):
        print(name, "vs leader", summary(scores(rows, name), scores(rows, "leader"), 8))
    for k, values in (
        ("seen", (True, False)),
        ("stage", ("advantage", "horizon", "contact")),
    ):
        for val in values:
            part = [r for r in rows if r.get(k) == val]
            print(
                k,
                val,
                len(part),
                sum("moves" in r for r in part),
                {m: difference(part, m, "base") for m in vote.MODES},
            )
    for r in active:
        print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("trial", type=Path)
    args = p.parse_args()
    report(list(dataset(args.control, args.trial)))
