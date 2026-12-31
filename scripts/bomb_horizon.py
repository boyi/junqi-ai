"""Postmortem only. Compare hypothetical and realized rollouts on the same pairs.

Actual ranks, referee states and future moves in this script are oracle
diagnostics, unavailable to the player and never saved as policy inputs.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import rotate
from junqi.models import reply_graph
from junqi.models.bomb_value import Panel, expectation
from junqi.search.evidence import Evidence
from junqi.search.paired import advance
from junqi.search.tree import Simulation, estimates
from junqi.training.storage import append, records
from scripts import siege_trial as agent
from scripts.after_rows import grouped
from scripts.bomb_rows import locate
from scripts.search_labels import replay_line

STEPS = (1, 4, 8, 16, 24, 40)
KEYS = ("masked", "rank_known", "board_known", *(f"played_{k}" for k in STEPS))


def difference(actor, sims):
    a, b = estimates(actor.search, sims)
    return a - b


@torch.no_grad()
def compare(actor, v, pair, board, lines, x, truth, response=None):
    scores = []
    for m, l in zip(pair, lines, strict=True):
        replay_line(board, v, m, l)
        scores.append(l["score"])
    fast = [Simulation(board, v.history) for _ in pair]
    actual = [Simulation(board, v.history) for _ in pair]
    gaps = {
        "masked": float(expectation(x)[-1]),
        "rank_known": x.rows[x.ranks.index(truth)][-1],
    }
    matches = Counter()
    for step in range(1, max(STEPS) + 1):
        if step == 1:
            for s, m in zip(fast, pair, strict=True):
                s.move(m)
        elif step <= 8:
            if response is None:
                advance(actor.search.replies if step <= 3 else actor, fast)
            else:
                reply_graph.advance(response, actor.search.replies, fast)
        for s, l in zip(actual, lines, strict=True):
            if step <= len(l["events"]):
                e = l["events"][step - 1]
                s.move(rotate(e[1:3], e[0]))
                if s.prefix[-1] != tuple(e):
                    raise ValueError("bad event")
        if step == 8:
            gaps["board_known"] = difference(actor, fast)
            for predicted, played in zip(fast, actual, strict=True):
                matches["arms"] += 1
                if len(played.prefix) > 1:
                    matches["answers"] += 1
                    matches["reply"] += int(predicted.prefix[1] == played.prefix[1])
                matches["prefix"] += int(predicted.prefix == played.prefix)
        if step in STEPS:
            gaps[f"played_{step}"] = difference(actor, actual)
    return {
        "gap": scores[0] - scores[1],
        "horizon": min(len(l["events"]) for l in lines),
        "estimate": gaps,
        "matches": dict(matches),
    }


def describe(rows):
    for horizon in (0, 8, 24):
        pool = [r for r in rows if r["horizon"] > horizon]
        if not pool:
            continue
        y = np.array([r["gap"] for r in pool])
        print("live beyond", horizon, len(pool), "nonzero", sum(y != 0))
        for k in KEYS:
            x = np.array([r["estimate"][k] for r in pool])
            print(
                k,
                "mse",
                round(float(np.mean((y - x) ** 2)), 5),
                "right",
                int(sum(x * y > 0)),
                "wrong",
                int(sum(x * y < 0)),
            )
    print("rollout matches", sum((Counter(r["matches"]) for r in rows), Counter()))


def run(base, sources, pairs, panels, output, start, stop, response):
    model = reply_graph.load(response) if response else None
    agent.setup(base)
    output.touch(exist_ok=False)
    items = zip(grouped(sources), records(pairs), records(panels), strict=True)
    rows = []
    for (n, row), sample, z in items:
        if sample["group"] != n or z["group"] != n:
            raise ValueError("wrong alignment")
        if start <= n < stop and "panel" in z:
            v, old, pair, board, ref = locate(row, sample)
            truth = -board[Evidence(v.history).at[pair.bomb[1]]]
            lines = [ref, sample["line"]] if pair.bomb == old else [sample["line"], ref]
            if truth != z["rank"] or z["scores"] != [l["score"] for l in lines]:
                raise ValueError("mismatched labels")
            d = compare(
                agent.actor, v, pair, board, lines, Panel(*z["panel"]), truth, model
            )
            d["group"] = n
            append(output, [d])
            rows.append(d)
        if n + 1 == stop:
            break
    else:
        raise ValueError("missing rows")
    if not rows:
        raise ValueError("empty diagnostic")
    describe(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("pairs", type=Path)
    p.add_argument("panels", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, default=768)
    p.add_argument("--stop", type=int, default=992)
    p.add_argument("--response", type=Path)
    run(**vars(p.parse_args()))
