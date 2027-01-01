"""How often does 140 itself invite an uncompensated loss or equal exchange?"""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import interpose
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import handoff_trial


def find(own, first, h):
    mem = Memory(own, 0, first)
    for t, e in enumerate(h):
        m = tuple(e[1:3])
        if not e[0] and interpose.exposed(mem.board, m):
            v = mem.decision()
            g = Guard(v, Evidence(v.history))
            yield t, interpose.intruders(g, m), bool(g.danger or g.probes or g.forced)
        mem.push(e)


def count(g):
    h = g["events"]
    c = Counter(roles=1)
    for t, xs, urgent in find(private_setup(g["board"], 0), g["first"], h):
        c["officer"] += 1
        if not xs:
            continue
        c["cases"] += 1
        c["urgent"] += int(urgent)
        if t + 1 < len(h):
            _, i, j, k = h[t + 1][:4]
            if i in xs and j == h[t][2]:
                if k not in (1, 3):
                    raise ValueError("impossible capture")
                if (
                    k == 1
                    and t + 2 < len(h)
                    and h[t + 2][2] == j
                    and h[t + 2][3] in (1, 3)
                ):
                    raise ValueError("missed counter")
                c["taken" if k == 1 else "trade"] += 1
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    stats = Counter()
    for g in handoff_trial.source(args.paths):
        c = count(g)
        if c["cases"]:
            print(g["group"], g["game"], g["side"], g["score"], dict(c), flush=True)
        stats.update(c)
    print(dict(stats))
