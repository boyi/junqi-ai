"""Counterfactual rail drills selected on a broad-policy reference.

At each first divergence test the recorded synthetic board and a compatible
high-rank substitution. No board or drill labels go to either defender.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from junqi.envs.game import rotate
from junqi.search.counter import State, decide, window
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.siege import propose
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts import siege_trial as trial
from scripts.deadline_pairs import inputs


def substitute(v, cell, rank):
    ev = Evidence(v.history)
    sampler = Sampler(ev, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(950000 + len(v.history))
    for _ in range(64):
        assignment = sampler.draw(rng, fixed={ev.at[cell]: rank})
        b = opening(v)
        for i, r in assignment.items():
            b[i] = -r
        try:
            s = Simulation(b, v.history)
        except ValueError:
            continue
        if not s.game.is_terminal() and s.decision() == v:
            return b
    raise ValueError("no compatible substitution")


def rush(u, path, slow):
    if u.board[59 - path[-1]] != -12:
        raise ValueError("attack target is not public")
    legal = [
        j
        for j in range(len(path) - 1, 0, -1)
        if rotate((path[0], path[j]), 1) in u.actions
    ]
    if not legal:
        return None
    j = legal[int(slow and len(legal) > 1)]
    return rotate((path[0], path[j]), 1), path[j:]


def defend(u, mode, state):
    if mode == "094":
        _, q = propose(trial.actor, u, state.remaining)
        return q.move, State(q.remaining)
    _, step = decide(trial.actor, u, state, broad=mode == "broad")
    return step.move, step.state


def play(b, v, path, mode, slow):
    s = Simulation(b, v.history)
    if s.decision() != v:
        raise ValueError("changed public prefix")
    state = State()
    while True:
        m, state = defend(s.decision(), mode, state)
        s.move(m)
        if s.game.is_terminal():
            break
        if m[1] == path[0] and s.prefix[-1][3] in (1, 3):
            return "removed", s.prefix
        attack = rush(s.decision(), path, slow)
        slow = False
        if not attack:
            return "blocked", s.prefix
        a, path = attack
        s.move(a)
        if s.game.is_terminal():
            break
        if s.prefix[-1][3] in (2, 3):
            return "removed", s.prefix
    return ("lost" if s.game.get_rewards()[0] < 0 else "other"), s.prefix


def sample(job):
    r, p, z, tag = job
    b = r["initial"] if p == 0 else [-x for x in r["initial"][::-1]]
    v = decision(r, z["t"])
    path = window(v, tuple(z["old"]))
    if not path:
        raise ValueError("incorrect reference")
    rows = []
    for label, army in (("original", b), ("high", substitute(v, path[0], z["rank"]))):
        for slow in (False, True):
            for mode in ("094", "broad", "095"):
                result, line = play(army, v, path, mode, slow)
                if mode == "broad" and tuple(line[0][1:3]) != tuple(z["move"]):
                    raise ValueError("unexpected initial move")
                if label == "high" and mode == "094" and not slow and result != "lost":
                    raise ValueError("referee contradicts conditional loss")
                rows.append(
                    {
                        "tag": tag,
                        "board": label,
                        "slow": slow,
                        "mode": mode,
                        "result": result,
                        "line": line,
                    }
                )
    return rows


def roots(sources, reference):
    rows = (r for path in sources for r in inputs(path))
    for n, (r, x) in enumerate(zip(rows, records(reference), strict=True), 1):
        if r["key"] != x["key"]:
            raise ValueError("wrong layout")
        for g in x["games"]:
            z = g["trace"][0]
            if z["mode"] == "start":
                f, p = g["first"], g["side"]
                yield r["pair"][f], p, z, [n, f, p, z["t"] + 1]


def run(base, sources, reference, target, workers):
    target.touch(exist_ok=False)
    counts = Counter()
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base,)
    ) as pool:
        for rows in pool.map(sample, roots(sources, reference)):
            append(target, rows)
            counts.update((r["board"], r["slow"], r["mode"], r["result"]) for r in rows)
    print(sorted(counts.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
