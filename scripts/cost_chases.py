"""How often did the frozen rival actually choose the chase that we tried to stop?"""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import exit_cost, pursuit_trap
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts.cost_trial import read


def chosen(h, t, forcing):
    if t + 1 == len(h):
        return False
    e = h[t + 1]
    return not e[3] and tuple(e[1:3]) in forcing


def delayed(h, t, forcing):
    """Same enemy piece making the same quiet chase, one or two enemy turns later."""
    candidates = set(forcing)
    for i, e in enumerate(h[t + 1 : t + 6]):
        side, x, y, contact = e[:4]
        if i and side and not contact and (x, y) in candidates:
            return True
        if side:
            candidates = {m for m in candidates if m[0] != x}
        elif contact in (1, 3):
            candidates = {m for m in candidates if m[0] != y}
    return False


def report(path, paths):
    totals = Counter()
    for g, r, record, h, y, p, z in read(path, paths):
        if "ply" not in record or record["offers"][-1]["stake"]:
            continue
        t = record["ply"]
        v = reconstruct(private_setup(g["board"], 0), 0, g["first"], h[:t])
        guard = Guard(v, Evidence(v.history))
        old = tuple(r["edits"][len(record["offers"]) - 1][1])
        forcing = pursuit_trap.traps(guard, old)
        if not forcing:
            raise ValueError("missing old pursuit")
        totals["n"] += 1
        totals["gain"] += z > y
        totals["loss"] += z < y
        arms = [("prior", h), ("new", p)]
        if len(record["offers"]) == 1:
            arms.append(("base", g["events"]))
            totals["base_n"] += 1
        for name, arm in arms:
            a = tuple(arm[t][1:3])
            allowed = exit_cost.allows(guard, a, forcing)
            pressure = forcing & pursuit_trap.traps(guard, a, pressures=True)
            hit = chosen(arm, t, forcing)
            for k, v1 in (
                ("available", bool(allowed)),
                ("pressure", bool(pressure)),
                ("played", hit),
                ("delayed", not hit and delayed(arm, t, forcing)),
                ("played_pressure", chosen(arm, t, pressure)),
                ("combat", t + 1 < len(arm) and bool(arm[t + 1][3])),
            ):
                totals[name + "_" + k] += v1
                totals[name + "_" + k + "_loss"] += v1 and z < y
    print(dict(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    options = p.parse_args()
    report(options.path, options.paths)
