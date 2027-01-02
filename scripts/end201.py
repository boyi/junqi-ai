"""Post-game only. Branch on every certified last-turn defence, deduplicate identical games."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.search import blockade
from junqi.search.evidence import Evidence, combat
from junqi.search.rescue import Defence
from scripts import audit198, proof196
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.lines200 import run as multi
from scripts.report201 import paired
from scripts.save_worlds import Prefix


def look_back(b, f, h):
    # Infer the rank ONLY for the postmortem from the last trade. In particular
    # these constraints are not fed to the branch player or decision logger.
    v = reconstruct(private_setup(b, 0), 0, f, h[:-2])
    d = Defence(v)
    if h[-1][1:4] != [51, 54, 3] or h[-2][1:4] != [48, 54, 0]:
        raise ValueError("different trade")
    token = Evidence(v.history).at[51]
    ranks = frozenset(r for r in d.guard.known[51] if combat(r, v.board[48]) == 3)
    if ranks != {3}:
        raise ValueError("ambiguous attacker")
    for back in range(3):
        past, old = d.past(back) if back else (d, (48, 54))
        cell = Evidence(past.v.history).location[token]
        print(
            "conditional",
            len(past.v.history) + 1,
            old,
            proof196.certificate(past, cell, ranks, 3),
        )

    # The apparent win on K2 also allows an immediate loss in the real
    # position. Check what the other player could know before that trade.
    g = Game(b, f)
    for event in h[:101]:
        if g.step(tuple(event[1:3])) != event:
            raise ValueError("wrong prefix")
    opening = h[:101] + [g.step((53, 51))]
    army, first, events = games.orient(b, f, opening, 1)
    opponent = reconstruct(private_setup(army, 0), 0, first, events)
    possibility = blockade.analyze(opponent, (13, 8))
    g.step((46, 51))
    if g.result() != (1, "blocked"):
        raise ValueError("expected immediate blockade")
    print("K2", possibility, g.result())


def jobs(control, treatment):
    for (i, _, b, f), *rows in paired(control, treatment):
        seen = set()
        for label, r in zip(("control", "once", "repeated"), rows, strict=True):
            h = r["events"]
            key = tuple(map(tuple, h))
            if r["score"] != 0 or key in seen:
                continue
            seen.add(key)
            _, alarms = audit198.review(dict(r, board=b, first=f))
            for depth, ply, _, loss, options in alarms:
                if loss or depth == 1:
                    for move in options:
                        yield (
                            (i + 1, label, ply, "cover"),
                            b,
                            f,
                            h[: ply - 1],
                            depth,
                            move,
                        )
            if i == 18 and f == 1 and label == "control":
                look_back(b, f, h)
                v = reconstruct(private_setup(b, 0), 0, f, h[:101])
                for move in v.actions:
                    yield (19, label, 102, "all"), b, f, h[:101], 1, move


def run(job):
    key, b, f, h, depth, m = job
    if depth > 1:
        branch = multi(((key[0], f, False), b, h, depth, m))
        line = h + branch["tail"]
        y = branch["score"]
    else:

        def make():
            return Prefix(player(), prefix, 0), Prefix(player(), prefix, 1)

        g = Game(b, f)
        for event in h:
            if g.step(tuple(event[1:3])) != event:
                raise ValueError("bad prefix")
        prefix = h + [g.step(m)]
        line, y, *_ = games.verified(b, f, make)
    if line[: len(h)] != h or tuple(line[len(h)][1:3]) != m:
        raise ValueError("wrong branch")
    return {"key": key, "move": m, "score": y, "tail": line[len(h) :]}


def report(schedule, path):
    totals = Counter()
    with path.open() as src:
        for (key, b, f, h, d, m), r in zip(schedule, map(json.loads, src), strict=True):
            line = h + r["tail"]
            if (
                tuple(r["key"]) != key
                or tuple(r["move"]) != m
                or line[len(h)][:3] != [0, *m]
                or games.ev.arena.result(b, f, line) != r["score"]
                or (key[-1] == "cover" and r["score"] == 0 and len(r["tail"]) <= 2 * d)
            ):
                raise ValueError("wrong outcome")
            reason = ending(b, f, line)
            print(key, m, r["score"], len(line), reason)
            totals[key, r["score"]] += 1
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("treatment", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    schedule = list(jobs(a.control, a.treatment))
    games.write(a.output, a.workers, run, schedule)
    report(schedule, a.output)
