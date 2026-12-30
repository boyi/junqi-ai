"""Replay 061 controls until the first certified departure in each seat."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.search.siege import eligible, plan, propose
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.hq_trial import scores
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.window_audit import worlds


def setup(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)


def verify_step(v, old, remaining, q):
    seen = 0
    for _, b in worlds(v, 940000 + len(v.history)):
        u = Simulation(b, v.history).decision()
        if u != v or propose(actor, u, remaining) != (old, q):
            raise ValueError("proposal changed after hidden substitution")
        seen += 1
    if seen != 2:
        raise ValueError("incomplete substitution check")


def finish(board, v, old, q):
    s = Simulation(board, v.history)
    if s.decision() != v or choose(actor, v) != old:
        raise ValueError("different control")
    remaining = 0
    trace = []
    while True:
        if q.depth:
            verify_step(v, old, remaining, q)
            trace.append(
                {"t": len(v.history), "old": old, "move": q.move, "depth": q.depth}
            )
        remaining = q.remaining
        s.move(q.move)
        if s.game.is_terminal():
            break
        s.move(choose(actor, s.decision()))
        if s.game.is_terminal():
            break
        v = s.decision()
        old, q = propose(actor, v, remaining)
    line = {"score": (1 + s.game.get_rewards()[0]) / 2, "events": s.prefix}
    return trace, line


def contest(row):
    games = []
    for f, r in enumerate(row["pair"]):
        b = r["initial"]
        mem = [Memory(private_setup(b, p), p, f) for p in (0, 1)]
        done = set()
        for event in r["events"]:
            p = event[0]
            # The control is a verified deterministic policy. Its non-quiet
            # moves and positions outside this window can never start a plan.
            if (
                p not in done
                and event[3] == 0
                and sum(x < 0 for x in mem[p].board) <= 10
            ):
                v = mem[p].decision()
                old = rotate(event[1:3], p)
                if eligible(v, old):
                    q = plan(actor, v, old)
                    if q.move != old:
                        board = [-z for z in reversed(b)] if p else b
                        trace, line = finish(board, v, old, q)
                        replay_line(board, v, q.move, line)
                        games.append(
                            {
                                "mode": "094",
                                "side": p,
                                "first": f,
                                "base": score(r, p),
                                "trace": trace,
                                "line": line,
                            }
                        )
                        done.add(p)
                        if len(done) == 2:
                            break
            for m in mem:
                m.push(event)
    return {"key": row["key"], "games": games}


def run(base, sources, target, workers, verify):
    if not verify:
        target.touch(exist_ok=False)
    rows = [row for path in sources for row in inputs(path)]
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(base,)) as pool:
        played = pool.map(contest, rows)
        if verify:
            for a, b in zip(played, records(target), strict=True):
                if json.loads(json.dumps(a)) != b:
                    raise ValueError("different replay")
        else:
            for out in played:
                append(target, [out])
    points = []
    changes = 0
    for row, out in zip(rows, records(target), strict=True):
        if row["key"] != out["key"]:
            raise ValueError("wrong layout")
        points.append(scores(row, out, "094"))
        changes += len(out["games"])
    print(summary(points), "changed games", changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("target", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
