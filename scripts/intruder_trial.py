"""Compare 109 and a uniform-rank ablation on paired, replayable 061 controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.search.intruder import decide, eligible
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.hq_trial import scores
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def setup(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)


def run_from(b, v, old, result, uniform):
    sim = Simulation(b, v.history)
    if sim.decision() != v:
        raise ValueError("inconsistent control prefix")
    start = v
    first = result.move
    trace = []
    plan = None
    while True:
        m = choose(actor, v)
        q = decide(actor, v, m, plan, uniform=uniform)
        if not trace and (m != old or result != q):
            raise ValueError("cannot reproduce divergence")
        if q.plan or plan:

            def policy(u, pending):
                proposal = choose(actor, u)
                return proposal, decide(actor, u, proposal, pending, uniform=uniform)

            verify(v, plan, (m, q), policy=policy)
            trace.append(
                {
                    "t": len(v.history),
                    "old": m,
                    "move": q.move,
                    "saved": q.saved,
                    "mass": q.mass,
                    "covered": q.plan.ranks if q.plan else (),
                    "follow": bool(plan),
                }
            )
        plan = q.plan
        sim.move(q.move)
        if sim.game.is_terminal():
            break
        sim.move(choose(actor, sim.decision()))
        if sim.game.is_terminal():
            break
        v = sim.decision()
    line = {"events": sim.prefix, "score": (1 + sim.game.get_rewards()[0]) / 2}
    replay_line(b, start, first, line)
    return trace, line


def play(item, uniform):
    n, row = item
    games = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        changed = set()
        for event in r["events"]:
            p, i, j, *_ = event
            if p not in changed:
                v = mem[p].decision()
                if eligible(v):
                    old = rotate((i, j), p)
                    q = decide(actor, v, old, uniform=uniform)
                    if q.move != old:
                        b = r["initial"]
                        if p:
                            b = [-x for x in b[::-1]]
                        trace, line = run_from(b, v, old, q, uniform)
                        games.append(
                            {
                                "first": f,
                                "side": p,
                                "trace": trace,
                                "line": line,
                                "mode": "uniform" if uniform else "109",
                            }
                        )
                        changed.add(p)
            for u in mem:
                u.push(event)
    return {
        "n": n,
        "key": row["key"],
        "games": games,
        "base": scores(row, {"games": []}, "061"),
    }


def run(base, paths, out, workers, uniform=False, check=False):
    expected = records(out) if check else None
    if not check:
        out.touch(exist_ok=False)
    mode = "uniform" if uniform else "109"
    before = []
    after = []
    hits = follow = 0
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(base,)) as pool:
        jobs = pool.map(partial(play, uniform=uniform), grouped(paths))
        for rec in jobs:
            if check:
                if json.loads(json.dumps(rec)) != next(expected, None):
                    raise ValueError(f"changed trial at layout {rec['n']}")
            else:
                append(out, [rec])
            points = rec["base"][:]
            before.append(rec["base"])
            for g in rec["games"]:
                k = 2 * g["side"] + g["first"]
                points[k] = g["line"]["score"]
                for step in g["trace"]:
                    hits += int(not step["follow"])
                    follow += int(step["follow"] and step["old"] != step["move"])
            after.append(points)
            if len(before) % 128 == 0:
                print(len(before), hits, follow, flush=True)
    if not before or check and next(expected, None) is not None:
        raise ValueError("invalid trial length")
    print("layouts", len(before), "interventions", hits, "changed replies", follow)
    report(before, after, labels=("061", mode))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
