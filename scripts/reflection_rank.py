"""Does a better opening belief also select a better branch? Score both separately."""

import argparse
import json
from collections import Counter
from math import fsum
from pathlib import Path
from statistics import mean

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140
from junqi.search import opening_rank as rank
from junqi.search import opening_vote as vote
from junqi.search.reflection import action
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import reflection_chase as chase
from scripts import reflection_report as audit
from scripts.replan_eval import summary


def freeze(paths, path):
    seen = chase.armies(chase.archive(paths))
    table = rank.fit(seen)
    if len(seen) != 1152:
        raise ValueError("missing archived armies")
    with path.open("x") as f:
        json.dump([[*k, d] for k, d in sorted(table.items())], f)
    print(len(seen), len(table), table[27, 32])


def load(path):
    return {
        (i, j): {int(k): n for k, n in counts.items()}
        for i, j, counts in json.loads(path.read_text())
    }


def label(view, search, table, board):
    prediction = rank.predict(search, view, table)
    if prediction is None:
        return None
    m = rank.observed(view)
    # The true identity is accessed only after both predictions have been made.
    actual = -board[m[0]]
    ans = {
        "middle": m == (27, 32),
        "won": view.history[0][3] == 1,
        "commander": actual == 9,
    }
    for name, d in zip(("raw", "adjusted"), prediction, strict=True):
        if actual not in d:
            raise ValueError("truth outside feasible set")
        ans[name] = (
            max(d, key=d.get) == actual,
            fsum((p - int(r == actual)) ** 2 for r, p in d.items()),
            d.get(9, 0.0),
        )
    return ans


@torch.no_grad()
def check(base, g, r, out, table):
    k = g["first"]
    chosen = out["scores"]["paired"]
    item = {"key": out["key"], "score": chosen}
    if not k:
        return item
    b = g["board"]
    h = g["events"][:1]
    v = reconstruct(private_setup(b, 0), 0, 1, h)
    item["label"] = label(v, base.actor.search, table, b)
    if "moves" not in out or item["label"] is None:
        return item
    moves = out["moves"]
    pair = moves["leader"], moves["revision"]
    x = vote.forecast(base, v, pair, table=table)
    if vote.forecast(base, v, pair) != tuple(map(tuple, r["gains"])):
        raise ValueError("changed original prediction")
    if vote.forecast(base, vote.mirror(v), tuple(map(action, pair)), table=table) != x:
        raise ValueError("asymmetric calibrated forecast")
    mode = "revision" if vote.prefer(x) else "leader"
    live = vote.Player(base, "paired", table=table)
    views = list(match.test_views(v, 1, h))
    if len(views) != 2:
        raise ValueError("missing seat")
    match.verify_choice(live, views, None, (moves[mode], advance140.State()))
    y = out["scores"][mode]
    changed = moves[mode] != moves["paired"]
    if changed:
        events = r["line"] if moves[mode] != moves["base"] else g["events"]
        path, result, *_ = games.verified(b, 1, lambda: (live, base))
        if (path, result) != (events, y):
            raise ValueError("different calibrated game")
    return dict(item, calibrated=True, gains=x, changed=changed, score=y)


def evaluate(table, control, trial):
    history = audit.past()
    base = games.ev.web.player
    with trial.open() as f:
        for g, r in zip(audit.source(control), map(json.loads, f), strict=True):
            out = audit.audit(g, r, history)
            yield out, check(base, g, r, out, table)


def report(rows, adjusted):
    labels = [r["label"] for r in adjusted if r.get("label")]
    for key in ("all", "won", "middle"):
        part = [r for r in labels if key == "all" or r[key]]
        if not part:
            continue
        print(key, len(part), "commander", sum(r["commander"] for r in part))
        for method in ("raw", "adjusted"):
            print(
                method,
                sum(r[method][0] for r in part),
                mean(r[method][1] for r in part),
                mean(r[method][2] for r in part),
            )
    ys = [r["score"] for r in adjusted]
    print(
        Counter(ys),
        sum(r.get("calibrated", False) for r in adjusted),
        sum(r.get("changed", False) for r in adjusted),
    )
    for name in ("base", "paired", "leader"):
        print(name, summary(ys, audit.scores(rows, name), 8))
    for a, b in zip(rows, adjusted, strict=True):
        if b.get("changed"):
            print(b["key"], a["scores"]["paired"], b["score"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", type=Path, nargs=6)
    mode.add_argument("--test", type=Path, nargs=2)
    a = p.parse_args()
    if a.fit:
        freeze(a.fit, a.table)
    else:
        games.ev.web.setup()
        data = load(a.table)
        v = reconstruct([0] * 30 + list(chase.OWN), 0, 1, [chase.EVENT])
        print(
            "game 13",
            rank.predict(games.ev.web.player.actor.search, v, data),
            flush=True,
        )
        rows, x = zip(*evaluate(data, *a.test), strict=True)
        report(rows, x)
