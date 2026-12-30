"""Play 095 versus 061 in both seats and both initiative orders."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search.counter import State, Turn, decide, start, window
from junqi.search.siege import eligible, plan
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import siege_trial as trial
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.hq_trial import scores
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.window_audit import worlds


def verify(v, state, old, q, broad):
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
        for _, b in worlds(v, 950000 + len(v.history) + 1000 * seed):
            other = Simulation(b, v.history).decision()
            flipped = reconstruct(
                private_setup([-x for x in b[::-1]], 1), 1, events[0][0], events
            )
            if (
                other != v
                or flipped != v
                or decide(trial.actor, flipped, state, broad=broad) != (old, q)
            ):
                raise ValueError("inconsistent decision under rotation or substitution")
            seen.add(tuple(b))
            if len(seen) == 2:
                return
    raise ValueError("missing distinct compatible layouts")


def finish(b, v, old, q, broad):
    s = Simulation(b, v.history)
    if s.decision() != v:
        raise ValueError("incorrect root")
    state = State()
    trace = []
    while True:
        if q.kind != "base":
            verify(v, state, old, q, broad)
            trace.append(
                {
                    "t": len(v.history),
                    "mode": q.kind,
                    "old": old,
                    "move": q.move,
                    "rank": q.rank,
                    "state": q.state,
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
        old, q = decide(trial.actor, v, state, broad=broad)
    line = {"score": (s.game.get_rewards()[0] + 1) / 2, "events": s.prefix}
    return trace, line


def first(v, old, broad):
    if eligible(v, old):
        q = plan(trial.actor, v, old)
        if q.depth:
            return Turn(q.move, State(q.remaining), "siege")
    if window(v, old):
        return start(v, old, broad=broad)


def contest(row, broad):
    games = []
    for f, r in enumerate(row["pair"]):
        b = r["initial"]
        mem = [Memory(private_setup(b, p), p, f) for p in (0, 1)]
        done = set()
        for event in r["events"]:
            p = event[0]
            # Both interventions require a quiet 061 proposal. Reuse only
            # the common prefix of a verified deterministic control game.
            if p not in done and event[3] == 0:
                v = mem[p].decision()
                old = rotate(event[1:3], p)
                q = first(v, old, broad)
                if q:
                    board = [-x for x in b[::-1]] if p else b
                    trace, line = finish(board, v, old, q, broad)
                    replay_line(board, v, q.move, line)
                    games.append(
                        {
                            "first": f,
                            "side": p,
                            "mode": "095",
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


def run(base, sources, target, workers, verify, broad):
    if not verify:
        target.touch(exist_ok=False)
    rows = [r for path in sources for r in inputs(path)]
    points = []
    changes = starts = 0
    expected = records(target) if verify else None
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base,)
    ) as pool:
        for r, x in zip(
            rows, pool.map(partial(contest, broad=broad), rows), strict=True
        ):
            if verify:
                if json.loads(json.dumps(x)) != next(expected, None):
                    raise ValueError("different replay")
            else:
                append(target, [x])
            points.append(scores(r, x, "095"))
            changes += len(x["games"])
            starts += sum(
                any(z["mode"] == "start" for z in g["trace"]) for g in x["games"]
            )
    if verify and next(expected, None) is not None:
        raise ValueError("extra replay")
    print(summary(points), "changed games", changes, "rail games", starts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--broad", action="store_true", help="also test speculative quiet redeployments"
    )
    run(**vars(p.parse_args()))
