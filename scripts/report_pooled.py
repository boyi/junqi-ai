"""Summarize 023 audit artifacts, matching different reports by the source decision."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np

from junqi.training.storage import records


def identity(r):
    return r["folder"], r["game"], r["ply"]


def index(rows):
    result = {}
    for row in rows:
        key = identity(row)
        if key in result:
            raise ValueError("duplicate decision")
        result[key] = row
    return result


def unstable(r):
    return len(set(map(tuple, r["rotated"]))) > 1


def decisions(changes, traces, effects, races):
    by_move, plans, results, attacks = map(index, (changes, traces, effects, races))
    if not by_move.keys() == plans.keys() == results.keys() == attacks.keys():
        raise ValueError("unmatched decision reports")
    stable, swings, danger, forcing = Counter(), Counter(), Counter(), Counter()
    for key, row in by_move.items():
        plan, effect, race = plans[key], results[key], attacks[key]
        if (row["moves"] != plan["moves"] or row["actual_relay"] != race["actual_loss"]
                or plan["rotated"][0] != row["moves"][0]):
            raise ValueError("different choice or exposure at first divergence")
        x, y = effect["observed"]
        delta = row["delta"]
        if y - x != delta or bool(delta) != ("continued" in effect):
            raise ValueError("missing continuation or inconsistent delta")
        if delta:
            side = "up" if delta > 0 else "down"
            swings[side] += 1
            (a, b), (c, d) = effect["continued"]
            if (a, d) != (x, y):
                raise ValueError("observed lines changed")
            if (b - a) * delta > 0 and (d - c) * delta > 0:
                stable[side] += 1
        for field, totals in (("actual_loss", danger), ("actual_win", forcing)):
            labels = {(False, False): "neither", (True, True): "both",
                      (False, True): "only_new", (True, False): "only_old"}
            totals[labels[tuple(race[field])]] += 1
    return dict(
        n=len(by_move), unstable=sum(map(unstable, plans.values())),
        results=swings, consistent=stable, danger=danger, attack=forcing,
        independent={k: [mean(r[k][i] for r in results.values()) for i in (0, 1)]
                     for k in ("score", "risks")} if results else {},
    )


def metrics(row, method):
    values, risk = np.array(row[method]).T
    outcome = np.array(row["scores"])
    error = values - outcome
    return [np.mean(error**2), np.var(error), np.mean((risk - row["risk"])**2),
            outcome[values.argmax()]]


def held_summary(rows, base, candidate, seed):
    """Average errors by position. Keep correlated teacher trials together."""
    seen, losses, games = set(), [], []
    for row, a, b in zip(rows, base, candidate, strict=True):
        key = row["source"], row["game"]
        if key in seen or any(
            (r["source"], r["game"]) != key or r["ply"] != row["ply"]
            or r["actions"] != len(row["scores"]) for r in (a, b)
        ):
            raise ValueError("mismatched held game")
        seen.add(key)
        losses.append([metrics(row, m) for m in ("old", "new")])
        trials = []
        for x, y in zip(a["trials"], b["trials"], strict=True):
            if any(x[f] != y[f] for f in ("move", "count", "control")):
                raise ValueError("different intervention inputs")
            trials.append([x["control"], x["search"], y["search"]])
        if trials:
            games.append(trials)
    if not seen:
        raise ValueError("no held decisions")
    data = np.asarray(losses)
    rng = np.random.default_rng(seed)
    diff = data[:, 1] - data[:, 0]
    samples = np.vstack([
        diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1) for _ in range(50)
    ])
    result = dict(
        n=len(seen), metrics=["score_mse", "centered_mse", "risk_mse", "chosen_score"],
        means=data.mean(0).tolist(), delta95=np.quantile(samples, [0.025, 0.975], axis=0).tolist(),
    )
    if games:
        per_game = np.array([[mean(t[k]["score"] for t in g) for k in range(3)] for g in games])
        trials = [t for g in games for t in g]
        changes = [t[2]["score"] - t[0]["score"] for t in trials]
        result["intervention"] = dict(
            games=len(games), actions=len(trials), order=["004", "022", "023"],
            score_per_game=per_game.mean(0).tolist(),
            up=sum(z > 0 for z in changes), down=sum(z < 0 for z in changes),
            different_outcomes=sum(t[1] != t[2] for t in trials),
            totals={field: [sum(t[k][field] for t in trials) for k in range(3)]
                    for field in ("short", "score")},
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=401234)
    args = parser.parse_args()
    d = args.folder
    direct = json.loads((d / "test.json").read_text())
    first = decisions(direct["changes"], records(d / "trace.jsonl"),
                      records(d / "effects.jsonl"), records(d / "races.jsonl"))
    held = held_summary(records(d / "held.jsonl"), records(d / "teacher-base.jsonl"),
                        records(d / "teacher-races.jsonl"), args.seed)
    reference = list(records(d / "reference.jsonl"))
    print(json.dumps(dict(
        first=first, held=held, reference=dict(
            n=len(index(reference)), unstable=sum(map(unstable, reference)),
            changed=sum(r["moves"][0] != r["moves"][1] for r in reference),
        ),
    ), indent=2))
