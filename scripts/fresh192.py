"""Fixed unseen openings vs the public 140 player. Scores from the candidate's seat."""

import argparse
import json
from pathlib import Path
from random import Random

from junqi.envs.game import bucket, deal
from junqi.search import secured_attack
from scripts import relay_trial
from scripts.outlast_report import SCHEDULE, check, schedule
from scripts.secured_attack_trial import baseline, games

SEED = 4501192
BLOCKS = 24


def openings():
    rng = Random(SEED)
    armies = set()
    for block in range(BLOCKS):
        front = deal(rng, "test", "screen", "random")
        back = deal(rng, "test", "reserve", "random")
        back[:30] = front[:30]
        for layout, board in (("screen", front), ("reserve", back)):
            if any(bucket(h) != 9 for h in (board[30:], games.flip(board)[30:])):
                raise ValueError("not held out")
            armies.update(check.layout(board))
            for first in (0, 1):
                yield block, layout, board, first
    if len(armies) != 3 * BLOCKS:
        raise ValueError("duplicate army")


def fresh():
    jobs = list(openings())
    armies = {h for _, _, b, _ in jobs for h in check.layout(b)}
    for _, _, b, _ in schedule(SCHEDULE):
        if armies & check.layout(b):
            raise ValueError("army seen in an earlier cohort")
    return jobs


def run(job):
    block, layout, b, f = job
    other = games.ev.web.player
    old, y, *_ = games.verified(
        b, f, lambda: (secured_attack.Player(baseline()), other)
    )
    line, z, left, right = games.verified(
        b, f, lambda: (relay_trial.Record(False), other)
    )
    changes = left[0].changes
    if changes != right[0].changes:
        raise ValueError("plan changed with seat")
    if changes:
        k = changes[0][0]
        if old[:k] != line[:k] or old[k] == line[k]:
            raise ValueError("unexplained divergence")
        for change in changes:
            relay_trial.check(change, b, f, left[0].player)
    elif old != line or y != z:
        raise ValueError("unexplained change")
    return {
        "block": block,
        "layout": layout,
        "board": b,
        "first": f,
        "before": y,
        "score": z,
        "events": line,
        "old": old if changes else None,
        "entries": [c[0] for c in changes],
    }


def read(path):
    with path.open() as src:
        for job, row in zip(openings(), map(json.loads, src), strict=True):
            if job != tuple(row[k] for k in ("block", "layout", "board", "first")):
                raise ValueError("unexpected opening")
            b, f = job[2:]
            line = row["events"]
            if games.ev.arena.result(b, f, line) != row["score"]:
                raise ValueError("incorrect 191 score")
            entries = row["entries"]
            old = row["old"]
            if entries:
                k = entries[0]
                if (
                    not old
                    or sorted(set(entries)) != entries
                    or any(not 0 <= t < len(line) or line[t][0] != 0 for t in entries)
                    or k >= len(old)
                    or old[:k] != line[:k]
                    or old[k] == line[k]
                ):
                    raise ValueError("incorrect first change")
            elif old is not None:
                raise ValueError("unexpected control")
            else:
                old = line
            if games.ev.arena.result(b, f, old) != row["before"]:
                raise ValueError("incorrect 190 score")
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, fresh())
