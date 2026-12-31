"""Replay the 110 trajectories, forking from the first new 111 intervention."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models.policy import load_actor
from junqi.search import flank, last_guard
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.contact_trial import reference
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def seats(row, trial):
    parent = {(g["first"], g["side"]): g for g in trial["games"]}
    if len(parent) != len(trial["games"]) or any(
        g["mode"] != "110" for g in parent.values()
    ):
        raise ValueError("expected 110 controls")
    for f, r in enumerate(row["pair"]):
        for side in (0, 1):
            b = r["initial"] if not side else [-x for x in r["initial"][::-1]]
            events, points, _ = reference(r, side, None, None)
            if points != trial["base"][2 * side + f]:
                raise ValueError("incorrect baseline")
            g = parent.pop((f, side), None)
            busy = set()
            if g:
                t = g["trace"][0]["t"]
                if events[t][:3] != [0, *g["trace"][0]["old"]]:
                    raise ValueError("incorrect first intervention")
                events = events[:t] + g["line"]["events"]
                points = g["line"]["score"]
                for step in g["trace"]:
                    k = step["t"]
                    if events[k][:3] != [0, *step["move"]]:
                        raise ValueError("incorrect continuation")
                    busy.add(k)
            yield f, side, b, events, points, busy
    if parent:
        raise ValueError("unknown seat")


def setup(path, last=False, renew=False):
    global actor, strategy, rolling
    rolling = renew
    strategy = last_guard if last or renew else flank
    torch.set_num_threads(1)
    actor = load_actor(path)


def policy(v, pending):
    a = choose(actor, v)
    if rolling:
        return a, last_guard.decide(actor, v, a, pending, renew=True)
    return a, strategy.decide(actor, v, a, pending)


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
            raise ValueError("wrong intervention")
        follow = isinstance(pending, flank.Pledge)
        renewed = (
            follow and pending.remaining == 1 and isinstance(q.pending, flank.Pledge)
        )
        if renewed:
            follow = False
        if follow or isinstance(q.pending, flank.Pledge):
            verify(v, pending, (old, q), policy=policy)
            plan = pending if follow else q.pending
            trace.append(
                {
                    "t": len(v.history),
                    "old": old,
                    "move": q.move,
                    "follow": follow,
                    "token": plan.token,
                    "ranks": plan.ranks,
                    "depth": plan.remaining + int(not follow),
                }
            )
        if renewed:
            trace[-1]["renewed"] = True
        pending = q.pending
        sim.move(q.move)
    line = {"events": sim.prefix, "score": (1 + sim.game.get_rewards()[0]) / 2}
    replay_line(b, start, first.move, line)
    return trace, line


def run_seats(item):
    (n, row), parent = item
    if n != parent["n"] or row["key"] != parent["key"]:
        raise ValueError("wrong layout")
    before = parent["base"][:]
    games = []
    for f, p, b, ev, pts, busy in seats(row, parent):
        before[2 * p + f] = pts
        mem = Memory(private_setup(b, 0), 0, f ^ p)
        for t, event in enumerate(ev):
            if t and not event[0] and t not in busy and ev[t - 1][2] >= 25:
                v = mem.decision()
                if flank.eligible(v):
                    a = tuple(event[1:3])
                    q = strategy.rescue(actor, v, a)
                    if q.pending:
                        trace, line = finish(b, v, a, q)
                        games.append(
                            {"first": f, "side": p, "trace": trace, "line": line}
                        )
                        break
            mem.push(event)
    return {"n": n, "key": row["key"], "before": before, "games": games}


def run(base, trial, out, paths, workers=2, check=False, last=False, renew=False):
    expected = records(out) if check else None
    if not check:
        out.touch(exist_ok=False)
    before = []
    after = []
    hits = 0
    jobs = zip(grouped(paths), records(trial), strict=True)
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, last, renew)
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
            if len(before) % 128 == 0:
                print(len(before), hits, flush=True)
    if not before or check and next(expected, None) is not None:
        raise ValueError("incorrect length")
    print("layouts", len(before), "seats changed", hits, flush=True)
    report(
        before, after, labels=("110", "111C" if renew else "111B" if last else "111")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--last", action="store_true", help="test 111B with last-defender protection"
    )
    p.add_argument(
        "--renew",
        action="store_true",
        help="111C, allow a fresh defence on the last committed turn",
    )
    run(**vars(p.parse_args()))
