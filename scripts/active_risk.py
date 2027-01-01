"""Veto a first change that creates a new possible unanswered capture."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import private_setup
from junqi.search.evidence import combat
from scripts import active_check as check

ev = check.ev
ck = check.ck


def exposed(s, quiet):
    """Identify pieces by origin. Only the public pre-move position is used."""
    start, end = quiet
    if s.board[end] or quiet not in moves(s.board, 0):
        raise ValueError("expected a quiet move")
    _, q = next(ck.advance(s, quiet))
    victims = set()
    if q.quiet >= 70:
        return victims
    for a, rs in ck.replies(q):
        j = a[1]
        if not 1 <= q.board[j] <= 10:
            continue
        for (_, _, result), r in ck.advance(q, a, rs):
            if result != 1:
                continue
            answers = [r.board[i] for i, k in moves(r.board, 0) if k == j]
            if any(
                all(combat(own, enemy) == 2 for own in answers) for enemy in r.known[j]
            ):
                victims.add(start if j == end else j)
    return victims


def run(source, archive, runs):
    counts = Counter()
    base, original, filtered = [], [], []
    ev.web.setup()
    with source.open() as f:
        jobs = ev.data.jobs(archive, runs)
        for (g, i, r, row), rec in zip(jobs, map(json.loads, f), strict=True):
            if (g, i) != (rec["group"], rec["game"]):
                raise ValueError("out of order")
            base.append(rec["base"])
            original.append(rec["score"])
            if "at" not in rec:
                filtered.append(base[-1])
                continue
            # As with the active player, use only the first intervention.
            # A veto here keeps 140 unchanged for the entire game.
            t = rec["at"]
            h, y = ev.baseline(r, row)
            if y != base[-1] or h[t][1:3] != rec["old"]:
                raise ValueError("incorrect control")
            own = private_setup(r["board"], 0)
            v = ev.observe(own, r["first"], h[:t])
            s = ck.position(v)
            old = exposed(s, tuple(rec["old"]))
            new = exposed(s, tuple(rec["move"]))
            veto = bool(new - old)
            filtered.append(y if veto else original[-1])
            counts["veto" if veto else "kept"] += 1
            counts["other"] += int(bool(new - old - {rec["move"][0]}))
            print(g, i, sorted(old), sorted(new), y, original[-1], veto)
    print(dict(counts), Counter(filtered))
    print(ev.web.stats.report.summary(filtered, base, 4))
    print(ev.web.stats.report.summary(filtered, original, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--archive", nargs=3, action="append", default=[])
    p.add_argument("--runs", nargs=2, action="append", default=[])
    run(**vars(p.parse_args()))
