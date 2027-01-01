"""Reassess third-round survival once the opponent's reply is public."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import active
from scripts import outlast_rows as rows
from scripts.replan_eval import summary

ev = rows.ev


def play(job):
    g, p = job
    if any(g[k] != p[k] for k in ("group", "game")) or g["score"] != p["base"]:
        raise ValueError("mixed games")
    y = p.get("score", p["base"])
    if "at" not in p or p["offer"]["extra"] or len(p["suffix"]) <= 2:
        return y, y, False
    b, f, t = g["board"], g["first"], p["at"]
    own = private_setup(b, 0)
    prefix = g["events"][:t]
    line = prefix + p["suffix"]
    v = reconstruct(own, 0, f, line[: t + 2])
    safe = active.options(active.p.Defence(v), v.actions, 1, True)
    if not safe:
        return y, y, False
    # Restricting the ranked pool cannot displace its winner if retained.
    # The final defence keeps the original move whenever it already holds.
    if tuple(line[t + 2][1:3]) in safe and (
        len(line) <= t + 4
        or active.p.holds(
            active.p.Defence(reconstruct(own, 0, f, line[: t + 4])),
            [tuple(line[t + 4][1:3])],
            1,
        )
    ):
        return y, y, False
    # 149 can only start at an empty 140 state. Replay from that fork.
    player = rows.policy.Player(ev.web.player, extend=True)

    def run(seat):
        return ev.arena.play(player, b, f, seat, prefix=prefix)

    h, z = run(0)
    m = tuple(h[t + 2][1:3])
    if (
        run(1) != (h, z)
        or ev.arena.result(b, f, h) != z
        or h[: t + 2] != line[: t + 2]
        or rows.check.certify(rows.ck.position(v), m, 1, extra=True) is None
        or rows.check.depleted(ev.mobility(own, f, h, t), h[t:], z)
        or (
            len(h) > t + 4
            and not rows.ck.safe(
                rows.ck.position(reconstruct(own, 0, f, h[: t + 4])),
                tuple(h[t + 4][1:3]),
            )
        )
    ):
        raise ValueError("invalid extension")
    if y != z or (p["group"], p["game"]) == ("149b", 45):
        print(p["group"], p["game"], y, z, h[t + 2 : t + 7], flush=True)
    return y, z, h != line


def run(source, pairs):
    with (
        source.open() as a,
        pairs.open() as b,
        ProcessPoolExecutor(2, initializer=ev.web.setup) as pool,
    ):
        jobs = zip(map(json.loads, a), map(json.loads, b), strict=True)
        old, new, changed = zip(*pool.map(play, jobs), strict=True)
    print(len(old), sum(changed), summary(new, old, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "pairs"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
