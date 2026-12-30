"""096 vs 061. Compare the four seats with the matching 095 vs 061 controls."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search.counter import EMPTY
from junqi.search.recall import change, decide, invader
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import counter_trial
from scripts import siege_trial as trial
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.defensive_trades import follow
from scripts.hq_trial import scores
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.window_audit import worlds


def verify(v, state, expected, single=False, *, policy=None):
    if policy is None:
        policy = partial(decide, trial.actor, single=single)
    events = [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, _, x, y in v.history
    ]
    seen = set()
    for seed in range(4):
        for _, b in worlds(v, 960000 + len(events) + 1000 * seed):
            own = private_setup([-x for x in b[::-1]], 1)
            flipped = reconstruct(own, 1, events[0][0], events)
            if (
                Simulation(b, v.history).decision() != v
                or flipped != v
                or policy(flipped, state) != expected
            ):
                raise ValueError("hidden substitution or rotation changed decision")
            seen.add(tuple(b))
            if len(seen) == 2:
                return
    raise ValueError("missing distinct compatible formations")


def finish(b, v, move, review, single):
    s = Simulation(b, v.history)
    if s.decision() != v:
        raise ValueError("incorrect prefix")
    state = EMPTY
    trace = []
    while True:
        result = decide(trial.actor, v, state, single=single)
        old, q, report = result
        if not trace and (old != move or report != review or q.kind != "recall"):
            raise ValueError("cannot reproduce departure")
        if q.kind != "base":
            verify(v, state, result, single)
            trace.append(
                {
                    "t": len(v.history),
                    "mode": q.kind,
                    "old": old,
                    "move": q.move,
                    "state": q.state,
                    "comparison": report._asdict() if report else None,
                }
            )
        state = q.state
        s.move(q.move)
        if s.game.is_terminal():
            break
        s.move(choose(trial.actor, s.decision()))
        if s.game.is_terminal():
            break
        v = s.decision()
    return trace, {"score": (1 + s.game.get_rewards()[0]) / 2, "events": s.prefix}


def contest(pair, single, check_parent):
    row, parent = pair
    if row["key"] != parent["key"]:
        raise ValueError("incorrect reference order")
    if (
        check_parent
        and json.loads(json.dumps(counter_trial.contest(row, False))) != parent
    ):
        raise ValueError("incorrect 095 reference")
    branches = {(g["first"], g["side"]): g for g in parent["games"]}
    if len(branches) != len(parent["games"]) or any(
        g["mode"] != "095" for g in branches.values()
    ):
        raise ValueError("invalid parent")
    games = []
    points = scores(row, parent, "095")
    for f, r in enumerate(row["pair"]):
        for p in (0, 1):
            g = branches.get((f, p))
            trace = g["trace"] if g else []
            # The previous move may have left an interception pending, even
            # if the recorded reply did not trigger the planned response.
            busy = {z["t"] for z in trace}
            busy.update(z["t"] + 2 for z in trace if any(z["state"]))
            for v, m in follow(r, p, dict(g, changes=trace) if g else None):
                if len(v.history) in busy or invader(v, m) is None:
                    continue
                review = change(trial.actor, v, m, single=single)
                if not review:
                    continue
                b = [-x for x in r["initial"][::-1]] if p else r["initial"]
                log, line = finish(b, v, m, review, single)
                replay_line(b, v, review.move, line)
                games.append(
                    {
                        "first": f,
                        "side": p,
                        "base": points[2 * p + f],
                        "trace": log,
                        "line": line,
                    }
                )
                break
    return {"key": row["key"], "games": games}


def report(before, after, labels=("095", "096")):
    counts = Counter({0: 1})
    deltas = []
    changed = Counter()
    for a, b in zip(before, after, strict=True):
        d = int(2 * (sum(b) - sum(a)))
        deltas.append(d)
        changed.update((x, y) for x, y in zip(a, b, strict=True) if x != y)
        if d:
            updated = Counter()
            for k, n in counts.items():
                updated[k + d] += n
                updated[k - d] += n
            counts = updated
    p = sum(n for x, n in counts.items() if abs(x) >= abs(sum(deltas))) / sum(
        counts.values()
    )
    print(labels[0], summary(before))
    print(labels[1], summary(after))
    print(
        "score changes",
        dict(changed),
        "gain",
        sum(deltas) / 2,
        "nonzero layouts",
        sum(bool(d) for d in deltas),
        "paired p",
        p,
    )


def run(base, sources, parent, target, workers, verify_only, single, check_parent):
    if not verify_only:
        target.touch(exist_ok=False)
    expected = records(target) if verify_only else None
    rows = [r for path in sources for r in inputs(path)]
    pairs = list(zip(rows, records(parent), strict=True))
    before, after = [], []
    n = 0
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base,)
    ) as pool:
        work = partial(contest, single=single, check_parent=check_parent)
        for (r, ref), x in zip(pairs, pool.map(work, pairs), strict=True):
            if verify_only:
                if json.loads(json.dumps(x)) != next(expected, None):
                    raise ValueError("different replay")
            else:
                append(target, [x])
            a = scores(r, ref, "095")
            b = a.copy()
            for g in x["games"]:
                n += 1
                b[2 * g["side"] + g["first"]] = g["line"]["score"]
            before.append(a)
            after.append(b)
    if verify_only and next(expected, None) is not None:
        raise ValueError("extra replay")
    print("changed games", n)
    report(before, after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--verify", dest="verify_only", action="store_true")
    parser.add_argument(
        "--check-parent", action="store_true", help="regenerate and compare 095"
    )
    parser.add_argument(
        "--single", action="store_true", help="allow one sampled refutation"
    )
    run(**vars(parser.parse_args()))
