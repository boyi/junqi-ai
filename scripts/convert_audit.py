"""Independent terminal replay and tactical counts, including unchanged seats."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.audit_tactics import inspect, inspect_deep
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.convert_trial import MODES
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.search_labels import replay_line


def examine(v, m):
    return inspect(v, m) + inspect_deep(v, m)


def changed(r, g):
    p = g["side"]
    total = Counter(changed=1)
    line = g["line"]
    changes = g["changes"]
    start = changes[0]["t"]
    v = decision(r, start)
    b = r["initial"]
    if p:
        b = [-z for z in reversed(b)]
    if (
        r["events"][start][0] != p
        or g["base"] != score(r, p)
        or tuple(changes[0]["old"]) != rotate(r["events"][start][1:3], p)
    ):
        raise ValueError("incorrect branch root")
    replay_line(b, v, changes[0]["move"], line)
    sim = Simulation(b, v.history)
    by_turn = {z["t"]: z for z in changes}
    seen = 0
    for t, event in enumerate(line["events"], start):
        v = sim.decision()
        a = rotate(event[1:3], event[0])
        if not event[0]:
            total.update(examine(v, a))
        sim.move(a)
        if t in by_turn:
            x = by_turn[t]
            if (
                event[0]
                or tuple(x["move"]) != a
                or x["old"] == x["move"]
                or tuple(x["old"]) not in v.actions
            ):
                raise ValueError("wrong replacement")
            seen += 1
            total["failed_contact"] += event[3] == 2
            total["blocked"] += sim.game.result() == (0, "blocked")
    if seen != len(changes):
        raise ValueError("missing replacement")
    total["interventions"] += seen
    delta = line["score"] - g["base"]
    total["better" if delta > 0 else "worse" if delta < 0 else "equal"] += 1
    return total


def audit(sources, archive):
    controls = (r for path in sources for r in inputs(path))
    stats = {mode: Counter() for mode in ("061", *MODES)}
    for row, out in zip(controls, records(archive), strict=True):
        if row["key"] != out["key"]:
            raise ValueError("wrong layout")
        forks = {(g["first"], g["side"], g["mode"]): g for g in out["games"]}
        for f, r in enumerate(row["pair"]):
            mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
            for t, event in enumerate(r["events"]):
                p = event[0]
                c = examine(mem[p].decision(), rotate(event[1:3], p))
                stats["061"].update(c)
                for mode in MODES:
                    branch = forks.get((f, p, mode))
                    if branch is None or t < branch["changes"][0]["t"]:
                        stats[mode].update(c)
                for m in mem:
                    m.push(event)
        for (f, p, mode), g in forks.items():
            stats[mode].update(changed(row["pair"][f], g))
        if len(forks) != len(out["games"]):
            raise ValueError("duplicate divergence")
    for mode, c in stats.items():
        print(mode, dict(c))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("archive", type=Path)
    audit(**vars(parser.parse_args()))
