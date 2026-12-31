"""Secondary comparison of a public, rank-certified trade with 096 vs 061."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import confirmed_trade, counter
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import siege_trial as trial
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.contact_trial import index, reference
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def decide(v, state):
    return confirmed_trade.decide(trial.actor, v, state)


def finish(board, v, old, move):
    s = Simulation(board, v.history)
    if s.decision() != v:
        raise ValueError("incorrect prefix")
    trace = []
    state = counter.EMPTY
    while True:
        result = decide(v, state)
        ref, q = result
        if not trace and (ref.move != old or q.move != move or q.kind != "trade"):
            raise ValueError("different intervention")
        if q.kind != "base":
            verify(v, state, result, policy=decide)
            trace.append(
                {
                    "t": len(v.history),
                    "old": ref.move,
                    "move": q.move,
                    "mode": q.kind,
                    "state": q.state,
                }
            )
        state = q.state
        s.move(q.move)
        if q.kind == "trade" and s.prefix[-1][3] != 3:
            raise ValueError("incorrect engagement")
        if s.game.is_terminal():
            break
        s.move(choose(trial.actor, s.decision()))
        if s.game.is_terminal():
            break
        v = s.decision()
    return trace, {"score": (1 + s.game.get_rewards()[0]) / 2, "events": s.prefix}


def contest(item):
    (_, row), prev, main = item
    a, b = index(row, prev), index(row, main)
    if any(g["mode"] != "095" for g in a.values()):
        raise ValueError("wrong parent")
    before, after, games = [], [], []
    for p in (0, 1):
        for f, r in enumerate(row["pair"]):
            events, points, trace = reference(r, p, a.get((f, p)), b.get((f, p)))
            before.append(points)
            board = [-x for x in r["initial"][::-1]] if p else r["initial"]
            mem = Memory(private_setup(board, 0), 0, f ^ p)
            for t, e in enumerate(events):
                old = tuple(e[1:3])
                if (
                    not e[0]
                    and t not in trace
                    and not any(trace.get(t - 2, {}).get("state", ()))
                    and confirmed_trade.target(mem, old) is not None
                ):
                    v = mem.decision()
                    m = confirmed_trade.trade(v, old)
                    if m:
                        log, line = finish(board, v, old, m)
                        replay_line(board, v, m, line)
                        games.append(
                            {
                                "first": f,
                                "side": p,
                                "base": points,
                                "trace": log,
                                "line": line,
                            }
                        )
                        points = line["score"]
                        break
                mem.push(e)
            after.append(points)
    return {"key": row["key"], "policy": "trade", "games": games}, before, after


def run(base, sources, parent, main, output, workers, check):
    if not check:
        output.touch(exist_ok=False)
    expected = records(output) if check else None
    items = zip(grouped(sources), records(parent), records(main), strict=True)
    before, after = [], []
    total = 0
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base,)
    ) as pool:
        for out, a, b in pool.map(contest, items):
            if check:
                if json.loads(json.dumps(out)) != next(expected, None):
                    raise ValueError("incorrect comparison")
            else:
                append(output, [out])
            before.append(a)
            after.append(b)
            total += len(out["games"])
    if check and next(expected, None) is not None:
        raise ValueError("extra rows")
    print("changed games", total)
    report(before, after, labels=("096", "trade"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
