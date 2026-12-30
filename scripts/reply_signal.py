"""Offline only. Does the opponent's last quiet move distinguish a bomb?

Replay each candidate army up to, but excluding, the observed action. Give
the frozen opponent only its own masked view. Evaluate the resulting signal
on terminal synthetic 061 controls separately from 096's match scores.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.agents.inference import probabilities
from junqi.envs.game import rotate
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.recall import survey
from junqi.search.sampling import supported
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts import siege_trial as trial
from scripts.deadline_pairs import inputs


def forecast(actor, v):
    check(v)
    if len(v.history) < 2 or v.history[-2][3] or v.history[-1][3]:
        return
    away, i, j, *_ = v.history[-1]
    if not away or v.board[j] != -13:
        return
    ranks = supported(Evidence(v.history))[j]
    if 10 not in ranks or len(ranks) < 2:
        return
    panel = survey(v, j, ranks)
    if not panel:
        return
    observed = rotate((i, j), 1)
    hits = Counter(dict.fromkeys(sorted(ranks), 0))
    for initial, s in panel:
        u = Simulation(initial, v.history[:-1]).decision()
        check(u)
        if observed not in u.actions or s.decision() != v:
            raise ValueError("incompatible pre-move view")
        weights = probabilities(actor, u)
        if u.actions[weights.index(max(weights))] == observed:
            hits[u.board[observed[0]]] += 1
    return sorted(hits.items())


def signal(hits):
    return dict(hits)[10] >= 2 and not any(n for k, n in hits if k != 10)


def predict(row):
    results = []
    for f, r in enumerate(row["pair"]):
        for t in range(2, len(r["events"])):
            # The player's recorded proposal is a deterministic 061 move.
            # Avoid inspecting contact outcomes or assigning a true rank here.
            p, i, j = r["events"][t][:3]
            if (
                r["events"][t - 1][2] != j
                or r["events"][t - 1][3]
                or r["events"][t - 2][3]
            ):
                continue
            i, j = rotate((i, j), p)
            if j < 40:
                continue
            v = decision(r, t)
            if 9 in v.board or v.board[i] not in (7, 8):
                continue
            hits = forecast(trial.actor, v)
            if hits is None:
                continue
            policy = probabilities(trial.actor, v)
            if v.actions[policy.index(max(policy))] != (i, j):
                raise ValueError("incorrect control action")
            results.append({"first": f, "t": t, "hits": hits})
    return results


def grade(row, results):
    counts = Counter()
    for x in results:
        r = row["pair"][x["first"]]
        t = x["t"]
        p, i, j = r["events"][t][:3]
        v = decision(r, t)
        cell = rotate((i, j), p)[1]
        origin = Evidence(v.history).at[cell]
        # Reveal the label to the scorer only after receiving the forecast.
        bomb = abs(r["initial"][59 - origin if p else origin]) == 10
        counts["positions"] += 1
        counts["bombs"] += int(bomb)
        if signal(x["hits"]):
            counts["alarms"] += 1
            counts["correct"] += int(bomb)
    return counts


def run(base, sources, target, workers, check_only):
    rows = [r for path in sources for r in inputs(path)]
    if not check_only:
        target.touch(exist_ok=False)
        with ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(base,)
        ) as pool:
            for row, out in zip(rows, pool.map(predict, rows), strict=True):
                append(target, [{"key": row["key"], "forecasts": out}])
    counts = Counter()
    for row, x in zip(rows, records(target), strict=True):
        if row["key"] != x["key"]:
            raise ValueError("different reference order")
        counts.update(grade(row, x["forecasts"]))
    print("controls", len(rows) * 2, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--check-only", action="store_true", help="rescore existing forecasts"
    )
    run(**vars(parser.parse_args()))
