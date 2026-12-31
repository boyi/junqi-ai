"""Replay 112B controls and fork only at the first different quiet-table move."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models.policy import load_actor
from junqi.search import approach, quiet
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.flank_trial import seats
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def setup(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)


def controls(row, t, c, b):
    parents = [{(g["first"], g["side"]): g for g in data["games"]} for data in (c, b)]
    if any(len(p) != len(r["games"]) for p, r in zip(parents, (c, b), strict=True)):
        raise ValueError("duplicate branch")
    for f, p, board, events, score, _ in seats(row, t):
        for data, index in zip((c, b), parents, strict=True):
            if score != data["before"][2 * p + f]:
                raise ValueError("incorrect control score")
            fork = index.pop((f, p), None)
            if fork:
                start = fork["trace"][0]
                pos = start["t"]
                if events[pos][:3] != [0, *start["old"]]:
                    raise ValueError("incorrect intervention")
                events = events[:pos] + fork["line"]["events"]
                score = fork["line"]["score"]
        yield f, p, board, events, score
    if any(parents):
        raise ValueError("unknown seat")


def finish(board, v, proposal):
    start = v
    s = Simulation(board, v.history)
    if s.decision() != v:
        raise ValueError("invalid prefix")
    trace = []
    state = None
    while not s.game.is_terminal():
        v = s.decision()
        if s.game.current_player():
            s.move(choose(actor, v))
            continue
        # The first control move already includes all outstanding 112B
        # commitments. This override discards that plan exactly as in decide.
        if trace:
            raw = choose(actor, v)
            q = approach.decide(actor, v, raw, state, balanced=True)
            old = q.move
            state = q.pending
        else:
            old = proposal
        new = quiet.improve(actor, v, old)
        if new != old:
            verify(v, old, new, policy=lambda u, a: quiet.improve(actor, u, a))
            values = quiet.scores(v)
            trace.append(
                {
                    "t": len(v.history),
                    "old": old,
                    "move": new,
                    "before": values[old],
                    "after": values[new],
                }
            )
            state = None
        if not trace:
            raise ValueError("missing divergence")
        s.move(new)
    line = {"events": s.prefix, "score": (1 + s.game.get_rewards()[0]) / 2}
    replay_line(board, start, trace[0]["move"], line)
    return trace, line


def run_seats(job):
    (n, row), t, c, b = job
    if any(n != r["n"] or row["key"] != r["key"] for r in (t, c, b)):
        raise ValueError("incorrect layout")
    before = b["before"][:]
    games = []
    for f, p, board, events, score in controls(row, t, c, b):
        before[2 * p + f] = score
        mem = Memory(private_setup(board, 0), 0, f ^ p)
        for event in events:
            if not event[0] and sum(x < 0 for x in mem.board) <= 5:
                v = mem.decision()
                m = tuple(event[1:3])
                if quiet.improve(actor, v, m) != m:
                    trace, line = finish(board, v, m)
                    games.append({"first": f, "side": p, "trace": trace, "line": line})
                    break
            mem.push(event)
    return {"n": n, "key": row["key"], "before": before, "games": games}


def run(base, tempo, parent, trial, out, paths, workers=2, check=False):
    expected = records(out) if check else None
    if not check:
        out.touch(exist_ok=False)
    before = []
    after = []
    hits = 0
    jobs = zip(
        grouped(paths), records(tempo), records(parent), records(trial), strict=True
    )
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(base,)) as pool:
        for z in pool.map(run_seats, jobs):
            if check:
                if next(expected, None) != json.loads(json.dumps(z)):
                    raise ValueError("changed replay")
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
    report(before, after, labels=("112B", "112C"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "tempo", "parent", "trial", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
