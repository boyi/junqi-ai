"""Independent terminal replay and tactical counts, including unchanged seats."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.audit_tactics import inspect, inspect_deep
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.protected import capture_safe
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.convert_trial import AFTER, MODES, PROTECTED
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
            if g["mode"] in (*PROTECTED, *AFTER):
                if not capture_safe(v, a) or event[3] not in (1, 3):
                    raise ValueError("uncertified attack")
                total["traded"] += event[3] == 3
                if event[3] == 1 and t + 1 - start < len(line["events"]):
                    reply = line["events"][t + 1 - start]
                    if reply[2] == a[1] and reply[3] in (1, 3):
                        raise ValueError("immediate recapture")
            total["failed_contact"] += event[3] == 2
            total["blocked"] += sim.game.result() == (0, "blocked")
    if seen != len(changes):
        raise ValueError("missing replacement")
    total["interventions"] += seen
    delta = line["score"] - g["base"]
    total["better" if delta > 0 else "worse" if delta < 0 else "equal"] += 1
    return total


def audit(sources, archive, guarded=False, values=False):
    if values and guarded:
        raise ValueError("choose one policy group")
    modes = AFTER if values else PROTECTED if guarded else MODES
    controls = (r for path in sources for r in inputs(path))
    stats = {mode: Counter() for mode in ("061", *modes)}
    for row, out in zip(controls, records(archive), strict=True):
        if row["key"] != out["key"]:
            raise ValueError("wrong layout")
        if out.get("policy") != (
            "093" if values else "092" if guarded else None
        ) or any(g["mode"] not in modes for g in out["games"]):
            raise ValueError("wrong policy group")
        forks = {(g["first"], g["side"], g["mode"]): g for g in out["games"]}
        for f, r in enumerate(row["pair"]):
            mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
            for t, event in enumerate(r["events"]):
                p = event[0]
                c = examine(mem[p].decision(), rotate(event[1:3], p))
                stats["061"].update(c)
                for mode in modes:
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
    parser.add_argument(
        "--guarded", action="store_true", help="check both 092 variants"
    )
    parser.add_argument("--values", action="store_true")
    audit(**vars(parser.parse_args()))
