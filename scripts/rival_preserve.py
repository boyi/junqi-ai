"""Exploratory veto. Keep 140 if the relocation adds any senior exposure."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import rival_audit as audit
from scripts import screen_eval

ck, trial = audit.ck, audit.trial
ev, guard = trial.ev, trial.guard


def independent(v, m):
    _, s = next(ck.advance(ck.position(v), m))
    return {
        (i, j, r)
        for (i, j), options in ck.replies(s)
        for r in options
        if 7 <= s.board[j] <= 9 and r > s.board[j]
    }


def verify(job):
    (_, r), row = job
    y = r["score"]
    if (r["group"], r["game"], y) != (row["group"], row["game"], row["base"]):
        raise ValueError("wrong control")
    if "at" not in row:
        return {"base": y}, Counter()
    h, f, b, t = r["events"], r["first"], r["board"], row["at"]
    v = reconstruct(private_setup(b, 0), 0, f, h[:t])
    old, new = tuple(h[t][1:3]), tuple(row["suffix"][0][1:3])
    for m in (old, new):
        if guard.threats(v, m) != independent(v, m):
            raise ValueError("threat enumeration differs")
    added = independent(v, new) - independent(v, old)
    line = h[:t] + row["suffix"]
    if ev.arena.result(b, f, line) != row["score"]:
        raise ValueError("invalid line")
    if not added:
        # No further intervention after this point. The audited trial and
        # the veto variant make identical decisions for the entire game.
        return row, Counter(
            before=int(audit.lost(b, v, old, h, t)),
            after=int(audit.lost(b, v, new, line, t)),
        )
    player = guard.Player(ev.web.player, trial.model, preserve=True)
    for seat in (0, 1):
        if ev.arena.play(player, b, f, seat) != (h, y):
            raise ValueError("veto failed to restore original game")
    print("veto", r["group"], r["game"], sorted(added), flush=True)
    return {"base": y}, Counter(
        veto=1, unchanged_losses=int(audit.lost(b, v, old, h, t))
    )


def jobs(record):
    seen = set()
    for source, report, parts in record:
        with Path(report).open() as f:
            controls = trial.data.records(Path(source), parts.split(","))
            for x, q in zip(controls, map(json.loads, f), strict=True):
                key = q["group"], q["game"]
                if key in seen:
                    raise ValueError("duplicate game")
                seen.add(key)
                yield x, q


def run(folder, record, workers):
    stats = Counter()
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(folder,)
    ) as pool:
        for r, s in pool.map(verify, jobs(record)):
            rows.append(r)
            stats.update(s)
    print(dict(stats))
    screen_eval.report(rows, 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--record", action="append", nargs=3, required=True)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
