"""Join only matching decisions and distinguish short proofs from final scores."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from junqi.training.storage import records


def direction(x, y):
    return "up" if y > x else "down" if y < x else "same"


def direct(changes, traces):
    seen = set()
    tactical, outcomes, paired = Counter(), Counter(), Counter()
    labels, estimated = [], []
    slow = []
    for row, audit in zip(changes, traces, strict=True):
        key = row["folder"], row["game"], row["ply"]
        if key in seen or any(row[k] != audit[k] for k in ("folder", "game", "ply", "moves")):
            raise ValueError("mismatched or repeated divergence")
        seen.add(key)
        x, y = audit["observed"]
        delta = y - x
        if row["delta"] != delta or row["won"] != (y == 1) or bool(delta) != ("continued" in audit):
            raise ValueError("invalid observed outcome")
        outcomes[direction(x, y)] += 1
        if delta:
            (a, b), (c, d) = audit["continued"]
            if (a, d) != (x, y):
                raise ValueError("mismatched follow-up")
            if (b - a) * delta > 0 and (d - c) * delta > 0:
                paired[direction(x, y)] += 1
        if audit["realised"] != (row["won"] and row["left"] <= 5):
            raise ValueError("wrong conversion")
        tactical["proof"] += int(row["depth"] > 0)
        tactical["new_win"] += row["won"]
        tactical["old_short_available"] += audit["actual"][0]
        tactical["new_short_available"] += audit["actual"][1]
        tactical["won_in_five"] += audit["realised"]
        if audit["actual"][1] and not audit["realised"]:
            slow.append(key)
        labels.append(audit["teachers"])
        estimated.append(audit["estimated"])
    result = dict(changes=len(seen), tactical=tactical, slower=slow, outcomes=outcomes, consistent=paired)
    if labels:
        result["independent"] = [mean(t[i][0] for t in estimated) / 64 for i in (0, 1)]
        result["teacher_totals"] = {
            field: [[sum(t[i][j][field] for t in labels) for j in range(3)] for i in range(2)]
            for field in ("short", "score")
        }
    return result


def archive(old, follow):
    seen, totals, proof, revealed = set(), Counter(), Counter(), Counter()
    transitions = [Counter(), Counter()]
    for a, b in zip(old, follow, strict=True):
        key = a["folder"], a["game"]
        if key in seen or any(a[k] != b[k] for k in ("folder", "game", "score", "counts")):
            raise ValueError("mismatched 023 transcript")
        seen.add(key)
        totals.update(a["counts"])
        if a["counts"].get("proof"):
            proof[a["score"]] += 1
        if a["counts"].get("revealed"):
            revealed[a["score"]] += 1
        for moves, row in zip(transitions, (a, b)):
            if "change" in row:
                moves[direction(row["score"], row["result"]["score"])] += 1
    return dict(games=len(seen), totals=totals, proof=proof, revealed=revealed, changes=transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    d = parser.parse_args().folder
    results = json.loads((d / "test.json").read_text())
    extra = json.loads((d / "extra.json").read_text())
    print(json.dumps(dict(
        direct=direct(results["changes"], records(d / "trace.jsonl")),
        follow=direct(extra["changes"], records(d / "e-trace.jsonl")),
        archive=archive(records(d / "archive.jsonl"), records(d / "arch-follow.jsonl")),
        memory=Counter(direction(a["score"], b["score"]) for a, b in records(d / "memory.jsonl")),
    ), indent=2))
