"""Compare a secondary tie-breaker on the same verified 094 reference games."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import rotate
from junqi.search.sentry import decide, retain
from junqi.search.siege import Plan
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts import siege_trial as trial
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.hq_trial import scores
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.window_audit import worlds


def replay(r, g):
    p = g["side"]
    b = r["initial"]
    if p:
        b = [-a for a in reversed(b)]
    t = g["trace"][0]["t"]
    v = decision(r, t)
    s = Simulation(b, v.history)
    left = 0
    seen = {z["t"]: z for z in g["trace"]}
    trace = []
    # The two policies are identical until a sentry can stay at home.
    for n, e in enumerate(g["line"]["events"], t):
        if n in seen:
            z = seen.pop(n)
            if e[0] or e[1:3] != z["move"]:
                raise ValueError("inconsistent plan")
            q = Plan(tuple(z["move"]), z["depth"] - 1, z["depth"])
            if not left and retain(s.decision(), q) != q:
                break
            left = q.remaining
            trace.append(z)
        s.move(rotate(e[1:3], e[0]))
        if list(s.prefix[-1]) != e:
            raise ValueError("incorrect event")
    else:
        if seen or not s.game.is_terminal():
            raise ValueError("truncated reference")
        return g

    while not s.game.is_terminal():
        u = s.decision()
        if s.game.current_player():
            s.move(choose(trial.actor, u))
            continue
        old, q = decide(trial.actor, u, left)
        if q.depth:
            count = 0
            for _, board in worlds(u, 940000 + len(u.history)):
                other = Simulation(board, u.history).decision()
                if other != u or decide(trial.actor, other, left) != (old, q):
                    raise ValueError("changed under substitution")
                count += 1
            if count != 2:
                raise ValueError("missing substitutions")
            trace.append(
                {"t": len(u.history), "old": old, "move": q.move, "depth": q.depth}
            )
        s.move(q.move)
        left = q.remaining
    line = {"events": s.prefix, "score": (s.game.get_rewards()[0] + 1) / 2}
    replay_line(b, v, trace[0]["move"], line)
    return {**g, "trace": trace, "line": line}


def run(base, sources, reference, target, verify):
    trial.setup(base)
    if not verify:
        target.touch(exist_ok=False)
    points = []
    changed = 0
    original = records(target) if verify else None
    rows = (r for path in sources for r in inputs(path))
    for r, x in zip(rows, records(reference), strict=True):
        if x["key"] != r["key"] or x.get("sentry"):
            raise ValueError("wrong reference")
        games = [replay(r["pair"][g["first"]], g) for g in x["games"]]
        y = json.loads(json.dumps({**x, "games": games, "sentry": True}))
        points.append(scores(r, y, "094"))
        changed += sum(g != h for g, h in zip(y["games"], x["games"], strict=True))
        if verify:
            if y != next(original, None):
                raise ValueError("different replay")
        else:
            append(target, [y])
    if verify and next(original, None) is not None:
        raise ValueError("extra replay")
    print(summary(points), "changed from 094", changed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("reference", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
