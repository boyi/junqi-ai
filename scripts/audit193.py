"""Check the last three decisions of fresh losses and locate controller differences."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import cross193, last192, report193


def differences(rows):
    games = cross193.games
    pairs = list(report193.exchange(rows))
    for j, (same, delta) in enumerate(pairs):
        if same:
            continue
        i, t = divmod(j, 2)
        a, b = i * 4 + t, i * 4 + 3 - t
        r, s = rows[a], rows[b]
        _, _, line = games.orient(s["board"], s["first"], s["events"], 1)
        k = next(k for k, (u, v) in enumerate(zip(r["events"], line)) if u != v)
        if r["events"][k][0]:
            a, b = b, a
        print("first difference", a + 1, b + 1, "ply", k + 1, "gain", delta)


def audit(rows):
    differences(rows)
    ends = Counter()
    for i, r in enumerate(rows, 1):
        if r["score"]:
            continue
        b, f, line = r["board"], r["first"], r["events"]
        own = private_setup(b, 0)
        ends[last192.ending(b, f, line)] += 1
        for depth, (k, old, safe, status, lost, options, allowed) in enumerate(
            last192.losses(own, f, line), 1
        ):
            if safe or options or status:
                print(
                    i,
                    k + 1,
                    old,
                    "safe",
                    safe,
                    "covered",
                    status,
                    "forced",
                    lost,
                    "options",
                    options,
                    "allowed",
                    allowed,
                )
                if lost and options:
                    v = reconstruct(own, 0, f, line[:k])
                    for n in range(depth + 1, 6):
                        unknown = last192.unresolved(v, n)
                        print("unresolved at", n, unknown)
                        if not unknown:
                            break
    print("losses", ends)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("controls", type=Path)
    audit(list(cross193.read(p.parse_args().controls)))
