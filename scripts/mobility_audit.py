"""Count realized railway replies only after the referee has finished the game."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi._engine import moves

from junqi.audit_tactics import inspect_game
from junqi.envs.game import replay, rotate
from junqi.training.storage import records


def crossings(rec):
    # Full pre-move ranks are for the referee's legality comparison only.
    board = rec["initial"].copy()
    stats = {s: Counter() for s in rec["players"]}
    opened = []
    events = rec["events"]
    for t, (side, i, j, result, *_) in enumerate(events):
        totals = stats[rec["players"][side]]
        if t + 1 < len(events):
            p, x, y, outcome, *_ = events[t + 1]
            source, dest = rotate((x, y), side)
            if source < 30 <= dest and dest - source >= 10:
                totals["crossing"] += 1
                if (x, y) not in moves(board, p):
                    totals["opened"] += 1
                    totals["quiet_opened"] += result == 0
                    totals["landed"] += outcome in (0, 1)
                    totals["took_piece"] += outcome in (1, 3)
                    totals["senior"] += (
                        outcome in (1, 3) and 7 <= abs(board[i if y == j else y]) <= 9
                    )
                    opened.append(t + 1)
        if result != 2:
            board[j] = 0 if result == 3 else board[i]
        board[i] = 0
    return stats, opened


def batch(path):
    rows = list(records(path))
    if len(rows) != 32:
        raise ValueError("expected paired batch")
    stats = {name: Counter() for name in ("new", "old")}
    examples = []
    for rec in rows:
        replay(rec)
        rail, opened = crossings(rec)
        for name, counts in stats.items():
            counts.update(inspect_game(rec, name, deep=True))
            counts.update({"rail_" + k: v for k, v in rail[name].items()})
        for ply in opened:
            side = rec["events"][ply - 1][0]
            examples.append((rec["game"], ply, rec["players"][side]))
    return path.name, stats, examples


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for d in a.folders:
            files = sorted(d.glob("*.jsonl"))
            if not files:
                p.error("no paired games")
            total = {name: Counter() for name in ("new", "old")}
            cases = {}
            for filename, stats, opened in pool.map(batch, files):
                for side in stats:
                    total[side].update(stats[side])
                cases[filename] = opened
            print(
                json.dumps({"folder": d.name, "counts": total, "opened": cases}),
                flush=True,
            )
