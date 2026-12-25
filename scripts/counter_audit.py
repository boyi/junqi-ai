"""Compare first deviations and verify both thresholds share identical controls."""

import json
from collections import Counter
from junqi._engine import Game
from pathlib import Path
import sys

from junqi.training.storage import records
from scripts.scale_eval import metrics
from junqi.training.branches import decision
from junqi.models.belief import possibilities


def compare(reference, run, opponent):
    counts = dict(pairs=0, changed=0, same_target=0, certain=0)
    paths = sorted((reference / opponent).glob("*-control.jsonl"))
    for path in paths:
        control = run / opponent / path.name
        if path.read_bytes() != control.read_bytes():
            raise ValueError("control changed")
        new = control.with_name(control.name.replace("-control", "-new"))
        for a, b in zip(records(control), records(new), strict=True):
            if (a["initial"], a["first"]) != (b["initial"], b["first"]):
                raise ValueError("opening changed")
            counts["pairs"] += 1
            for ply, (old, other) in enumerate(zip(a["events"], b["events"])):
                if old == other:
                    continue
                v = decision(a, ply)
                i, j = old[1:3]
                x, z = other[1:3]
                if old[0] or other[0] or v.board[i] != 10 or v.board[j] >= 0 or v.board[x] == 10:
                    raise ValueError("unexpected first deviation")
                counts["changed"] += 1
                counts["same_target"] += int(j == z)
                counts["certain"] += int(j == z and max(possibilities(v.history)[j]) < v.board[x])
                break
            else:
                if a["events"] != b["events"] or a["result"] != b["result"]:
                    raise ValueError("incomplete game")
    report = json.loads((run / "results.json").read_text())
    if not counts["pairs"] or counts["pairs"] != report[opponent + "new"]["audit"]["games"]:
        raise ValueError("missing pairs")
    return counts


def pooled(run, seen):
    # Both opponents share the same 16 own layouts within a block.
    deltas = {}
    for opponent in ("a", "b"):
        values = []
        for p in sorted((run / opponent).glob("*-control.jsonl")):
            q = p.with_name(p.name.replace("-control", "-new"))
            control = list(records(p))
            new = list(records(q))
            if len(control) != 32:
                raise ValueError("incomplete block")
            for a, b in zip(control, new, strict=True):
                key = (tuple(a["initial"]), a["first"])
                if key in seen or (tuple(b["initial"]), b["first"]) != key:
                    raise ValueError("reused or mismatched start")
                seen.add(key)

                def score(r):
                    return (1, 0, 0.5)[r["result"][0]]

                values.append(score(b) - score(a))
        deltas[opponent] = values
    return metrics([(a + b) / 2 for a, b in zip(deltas["a"], deltas["b"], strict=True)], 431990)


def exchanges(run, role):
    c = Counter()
    for p in run.glob(f"*/*-{role}.jsonl"):
        for r in records(p):
            g = Game(r["initial"], r["first"])
            for player, i, j, outcome, *_ in r["events"]:
                if outcome:
                    b = g.get_global_state()[0]
                    if (b[i] if not player else b[j]) == 10:
                        rank = -(b[j] if not player else b[i])
                        kind = "low" if rank <= 5 else "high" if rank in (8, 9) else "other"
                        c[("passive_" if player else "active_") + kind] += 1
                g.step((i, j))
    return dict(c)


if __name__ == "__main__":
    ref, alternative, confirm = map(Path, sys.argv[1:])
    seen = set()
    for run in (ref, alternative, confirm):
        control = confirm if run == confirm else ref
        print(run, {arm: compare(control, run, arm) for arm in ("a", "b")})
        if run != ref:
            print(pooled(run, seen))
            print({role: exchanges(run, role) for role in ("control", "new")})
