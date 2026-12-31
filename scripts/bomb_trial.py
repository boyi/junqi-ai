"""Cross tactical policies against the same 061 opponent in both seats and initiatives."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import bomb_plan as plan
from junqi.search import commander, counter, sortie, value_search
from junqi.search.bomb_choice import target
from junqi.training.storage import append, records
from scripts import siege_trial as agent
from scripts.after_rows import grouped
from scripts.contact_trial import index, reference
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line
from scripts.sequence_stress import play


def setup(base, weights, modes, graph=None, response=None, value=None):
    global models, variants, engine
    agent.setup(base)
    if modes[0] in value_search.MODES:
        engine = value_search
        models = value_search.load(weights, value)
    elif modes[0] in sortie.MODES:
        engine = sortie
        models = sortie.exposure.load(weights)
    elif modes[0] in commander.MODES:
        engine = commander
        models = commander.load(weights)["track"]
    else:
        engine = plan
        models = plan.load(weights, graph, response)
    variants = modes


def available(trace, t):
    return t not in trace and not any(trace.get(t - 2, {}).get("state", ()))


def seat(r, f, p, prev, main):
    events, pts, trace = reference(r, p, prev, main)
    board = [-x for x in r["initial"][::-1]] if p else r["initial"]
    mem = Memory(private_setup(board, 0), 0, f ^ p)
    pending = dict.fromkeys(variants)
    out = {}
    for t, e in enumerate(events):
        if not pending or (engine is plan and 10 not in mem.board):
            break
        old = tuple(e[1:3])
        if not e[0] and available(trace, t):
            if engine is plan:
                if target(mem, old) is None:
                    mem.push(e)
                    continue
            elif not engine.candidate(mem, old):
                mem.push(e)
                continue
            v = mem.decision()
            picks = engine.consider(agent.actor, v, old, models, pending)
            # Different estimators often select the same intervention.
            # The first move is the only substitution. Continue with 096.
            lines = {}
            for mode, pick in picks.items():
                policy = partial(engine.decide, agent.actor, models, mode=mode)
                result = policy(v, plan.EMPTY)
                ref, m, state, q = result
                if (
                    ref.move != old
                    or q != pick
                    or state != plan.State(counter.EMPTY, True)
                    or m != pick.move
                ):
                    raise ValueError("inconsistent departure")
                verify(v, plan.EMPTY, result, policy=policy)
                if m not in lines:
                    lines[m] = play(v, board, m)
                    replay_line(board, v, m, lines[m])
                out[mode] = {
                    "first": f,
                    "side": p,
                    "base": pts,
                    "trace": [
                        {
                            "t": t,
                            "old": old,
                            "move": m,
                            "mode": q.reason,
                            "comparison": q.comparison._asdict(),
                        }
                    ],
                    "line": lines[m],
                }
                del pending[mode]
        mem.push(e)
    return pts, out


def contest(item):
    (_, row), prev, main = item
    a, b = index(row, prev), index(row, main)
    if any(g["mode"] != "095" for g in a.values()):
        raise ValueError("wrong parent")
    base = []
    saved = {k: [] for k in variants}
    scores = {k: [] for k in variants}
    for p in (0, 1):
        for f, r in enumerate(row["pair"]):
            pts, changes = seat(r, f, p, a.get((f, p)), b.get((f, p)))
            base.append(pts)
            for k in variants:
                if k in changes:
                    saved[k].append(changes[k])
                    scores[k].append(changes[k]["line"]["score"])
                else:
                    scores[k].append(pts)
    return {"key": row["key"], "variants": saved}, base, scores


def run(
    base,
    weights,
    sources,
    parent,
    main,
    output,
    workers,
    modes,
    check,
    graph=None,
    response=None,
    value=None,
):
    if not modes or not any(
        set(modes) <= set(family.MODES)
        for family in (plan, commander, sortie, value_search)
    ):
        raise ValueError("choose modes from one family")
    if (modes[0] in value_search.MODES) != (value is not None):
        raise ValueError("supply terminal value weights only for position modes")
    if modes[0] not in plan.MODES and (response is not None or graph is not None):
        raise ValueError("only bomb timing models use response weights")
    if "graph" in modes and (graph is None or response is None):
        raise ValueError("missing response or graph weights")
    if len(modes) != len(set(modes)):
        raise ValueError("repeated modes")
    if not check:
        output.touch(exist_ok=False)
    expected = records(output) if check else None
    items = zip(grouped(sources), records(parent), records(main), strict=True)
    before = []
    after = {k: [] for k in modes}
    changes = {k: Counter() for k in modes}
    with ProcessPoolExecutor(
        workers,
        initializer=setup,
        initargs=(base, weights, modes, graph, response, value),
    ) as pool:
        for out, pts, scores in pool.map(contest, items):
            if check:
                if json.loads(json.dumps(out)) != next(expected, None):
                    raise ValueError("different comparison")
            else:
                append(output, [out])
            before.append(pts)
            for k in modes:
                after[k].append(scores[k])
                changes[k].update(z["trace"][0]["mode"] for z in out["variants"][k])
    if check and next(expected, None) is not None:
        raise ValueError("extra comparison")
    for k in modes:
        print(k, changes[k])
        report(before, after[k], labels=("096", k))
    if "conditioned" in modes:
        for k in modes:
            if k != "conditioned":
                report(after[k], after["conditioned"], labels=(k, "conditioned"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=plan.MODES + commander.MODES + sortie.MODES + value_search.MODES,
        default=plan.MODES[:3],
    )
    p.add_argument("--value", type=Path)
    p.add_argument("--graph", type=Path)
    p.add_argument("--response", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
