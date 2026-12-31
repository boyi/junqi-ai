"""Evaluate 112 on paired layouts against a fixed 061, using 111C controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models.policy import load_actor
from junqi.search import approach, last_guard
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.flank_trial import seats
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def setup(path, balanced=False):
    global actor, use_balance
    use_balance = balanced
    torch.set_num_threads(1)
    actor = load_actor(path)


def policy(v, pending):
    old = choose(actor, v)
    return old, approach.decide(actor, v, old, pending, balanced=use_balance)


def finish(b, start, proposal, first):
    sim = Simulation(b, start.history)
    if sim.decision() != start:
        raise ValueError("wrong prefix")
    trace = []
    pending = None
    while not sim.game.is_terminal():
        v = sim.decision()
        if sim.game.current_player():
            sim.move(choose(actor, v))
            continue
        old, q = policy(v, pending)
        if not trace and (old != proposal or q != first):
            raise ValueError("wrong divergence")
        follow = isinstance(pending, approach.Cover)
        if follow or isinstance(q.pending, approach.Cover):
            verify(v, pending, (old, q), policy=policy)
            trace.append(
                {
                    "t": len(v.history),
                    "old": old,
                    "move": q.move,
                    "depth": pending.remaining if follow else 4,
                    "threat": q.threat,
                    "mass": q.mass,
                }
            )
        pending = q.pending
        sim.move(q.move)
    line = {"events": sim.prefix, "score": (1 + sim.game.get_rewards()[0]) / 2}
    replay_line(b, start, first.move, line)
    return trace, line


def controls(row, tempo, parent):
    # For a 111C fork, reconstruct every subsequent 111C plan. Its trace
    # alone does not record later 110 interventions and their deferred moves.
    changed = {(g["first"], g["side"]): g for g in parent["games"]}
    if len(changed) != len(parent["games"]):
        raise ValueError("duplicate control")
    for f, p, b, ev, pts, busy in seats(row, tempo):
        if pts != parent["before"][2 * p + f]:
            raise ValueError("wrong 110 score")
        branch = changed.pop((f, p), None)
        if branch:
            step = branch["trace"][0]
            t = step["t"]
            if t in busy or ev[t][:3] != [0, *step["old"]]:
                raise ValueError("wrong 111C fork")
            mem = Memory(private_setup(b, 0), 0, f ^ p)
            for e in ev[:t]:
                mem.push(e)
            pending = None
            busy = {k for k in busy if k < t}
            for k, e in enumerate(branch["line"]["events"], t):
                if not e[0]:
                    u = mem.decision()
                    q = last_guard.decide(
                        actor, u, choose(actor, u), pending, renew=True
                    )
                    if q.move != tuple(e[1:3]) or (k == t and not q.pending):
                        raise ValueError("wrong 111C continuation")
                    if pending or q.pending:
                        busy.add(k)
                    pending = q.pending
                mem.push(e)
            ev = ev[:t] + branch["line"]["events"]
            pts = branch["line"]["score"]
        yield f, p, b, ev, pts, busy
    if changed:
        raise ValueError("unknown control seat")


def run_seats(item):
    (n, row), tempo, parent = item
    if any(n != r["n"] or row["key"] != r["key"] for r in (tempo, parent)):
        raise ValueError("incorrect layout")
    games = []
    before = parent["before"][:]
    for f, p, b, ev, pts, busy in controls(row, tempo, parent):
        before[2 * p + f] = pts
        mem = Memory(private_setup(b, 0), 0, f ^ p)
        for t, e in enumerate(ev):
            if (
                t
                and not e[0]
                and t not in busy
                and not e[3]
                and ev[t - 1][2] >= 25
                and 9 not in mem.board
            ):
                v = mem.decision()
                a = tuple(e[1:3])
                if approach.eligible(v, a):
                    q = approach.rescue(actor, v, a, balanced=use_balance)
                    if q.pending:
                        trace, line = finish(b, v, a, q)
                        games.append(
                            {"first": f, "side": p, "trace": trace, "line": line}
                        )
                        break
            mem.push(e)
    return {"n": n, "key": row["key"], "before": before, "games": games}


def run(base, tempo, parent, out, paths, workers=2, check=False, balanced=False):
    expected = records(out) if check else None
    if not check:
        out.touch(exist_ok=False)
    before = []
    after = []
    hits = 0
    jobs = zip(grouped(paths), records(tempo), records(parent), strict=True)
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, balanced)
    ) as pool:
        for z in pool.map(run_seats, jobs):
            if check:
                if json.loads(json.dumps(z)) != next(expected, None):
                    raise ValueError("different intervention")
            else:
                append(out, [z])
            pts = z["before"][:]
            for g in z["games"]:
                hits += 1
                pts[2 * g["side"] + g["first"]] = g["line"]["score"]
            before.append(z["before"])
            after.append(pts)
            if len(before) % 64 == 0:
                print(len(before), hits, flush=True)
    if not before or check and next(expected, None) is not None:
        raise ValueError("incorrect length")
    print("layouts", len(before), "seats changed", hits, flush=True)
    report(before, after, labels=("111C", "112B" if balanced else "112A"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "tempo", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true")
    p.add_argument("--balanced", action="store_true")
    run(**vars(p.parse_args()))
