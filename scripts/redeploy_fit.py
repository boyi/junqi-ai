"""Hold out whole opening batches, then lock the weights for a fresh match."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.models import redeploy
from scripts.replan_eval import summary
from scripts.return_eval import SCHEDULE


def read(paths, tags):
    rows = []
    for path in paths:
        with path.open() as f:
            rows.extend(map(json.loads, f))
    expected = (
        (tag, k, s)
        for tag in tags
        for k in range(1, 4 * SCHEDULE[tag][1] + 1)
        for s in (0, 1)
    )
    for row, key in zip(rows, expected, strict=True):
        if tuple(row["key"][:3]) != key or row["base"] not in (0, 0.5, 1):
            raise ValueError("missing role or incorrect order")
        if "x" in row and row["base"] != row["y"]["base"]:
            raise ValueError("different reference")
    return rows


def report(rows, model=None):
    examples = [r for r in rows if "x" in r]
    models = {
        tag: model or redeploy.fit([e for e in examples if e["key"][0] != tag])
        for tag in dict.fromkeys(r["key"][0] for r in examples)
    }
    totals = Counter()
    by_batch = {}
    scores = []
    for r in rows:
        y = r["base"]
        if "x" in r:
            tag = r["key"][0]
            pick = redeploy.select(models[tag], r["x"])
            y = r["y"][pick]
            if model and (r["pick"] != pick or r["score"] != y):
                raise ValueError("different locked decision")
            totals[pick] += 1
            by_batch[tag] = by_batch.get(tag, 0) + y - r["base"]
        scores.append(y)
    print("decisions", len(examples), dict(totals), "delta", by_batch)
    print(
        "scores",
        Counter(scores),
        sum(scores),
        summary(scores, [r["base"] for r in rows], 8),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test:
        report(read(a.files, ("169",)), json.loads(a.model.read_text()))
    else:
        rows = read(a.files, redeploy.TRAIN)
        report(rows)
        model = redeploy.fit([r for r in rows if "x" in r])
        with a.model.open("x") as f:
            json.dump(model, f, allow_nan=False)
