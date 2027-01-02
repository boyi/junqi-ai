"""Bind paired decisions to the original game before counting score changes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.models.flag_signal import draws
from scripts.fresh201 import games, read
from scripts.observed201 import risks
from scripts.report200 import audit_side, interval


def verify_pair(job, base, row):
    i, _, b, f = job
    if (row["block"], row["first"]) != (i, f):
        raise ValueError("different opening")
    a = row["once"]
    z = row["repeated"]
    changes = z["changes"]
    if a["changes"] != changes[:1] or (len(changes) < 2 and a != z):
        raise ValueError("disagreement about first intervention")
    for path in (a, z):
        if games.ev.arena.result(b, f, path["events"]) != path["score"]:
            raise ValueError("bad outcome")
    for n, (reference, experiment) in enumerate(((base, a), (a, z))):
        x, y = reference["events"], experiment["events"]
        if n >= len(changes):
            if x != y:
                raise ValueError("unexplained change")
            continue
        c = changes[n]
        k = c["ply"] - 1
        if (
            not 30 <= k < min(len(x), len(y))
            or x[:k] != y[:k]
            or x[k][1:3] != c["search"]
            or y[k][1:3] != c["prior"]
        ):
            raise ValueError("incorrect branch point")
    last = 0
    for c in changes:
        k = c["ply"] - 1
        if not 30 <= k < len(z["events"]) or k < last:
            raise ValueError("invalid ply")
        h = z["events"][:k]
        v = reconstruct(private_setup(b, 0), 0, f, h)
        if (
            z["events"][k][:3] != [0, *c["prior"]]
            or tuple(c["search"]) not in v.actions
            or c["search"] == c["prior"]
            or not 0.4 <= c["probability"] <= 1
            or c["probability"] <= c["alternative"]
            or not 0 <= c["prior_q"] < c["search_q"] <= 1
            or type(c["reinforced"]) is not bool
        ):
            raise ValueError("inconsistent reversal")
        last = k + 2


def paired(control, treatment):
    with treatment.open() as src:
        for (job, base), row in zip(read(control), map(json.loads, src), strict=True):
            verify_pair(job, base, row)
            yield job, base, row["once"], row["repeated"]


def cost(b, f, line, k):
    e = line[k]
    reply = line[k + 1] if k + 1 < len(line) else None
    return risks(b, f, line[:k], tuple(e[1:3]), reply)


def tactical(pairs):
    """Use the same short, forced-loss tests on each distinct ending."""
    for (i, _, b, f), *lines in pairs:
        results = {}
        for label, r in zip(("control", "once", "repeated"), lines, strict=True):
            if r["score"] != 0:
                continue
            key = tuple(map(tuple, r["events"]))
            if key not in results:
                results[key] = audit_side(b, f, r)
            end, cases = results[key]
            for depth, ply, move, lost, count in cases:
                if lost or depth == 1:
                    yield label, i + 1, f, end, depth, ply, move, count


def summarize(pairs):
    for label, t in (("control", 1), ("once", 2), ("repeated", 3)):
        scores = [r[t]["score"] for r in pairs]
        diffs = [r[t]["score"] - r[1]["score"] for r in pairs]
        print(
            label,
            Counter(scores),
            sum(scores),
            sum(scores[::2]),
            sum(scores[1::2]),
            sum(diffs),
            tuple(float(x) for x in interval(diffs)),
        )
    tally = Counter()
    for (i, _, b, f), base, once, z in pairs:
        changes = z["changes"]
        tally["trajectories"] += 2 + int(len(changes) > 1)
        tally["plies"] += sum(len(r["events"]) for r in (base, z))
        if len(changes) > 1:
            tally["plies"] += len(once["events"])
        for c in changes:
            tally["reinforced" if c["reinforced"] else "direct"] += 1
            h = z["events"][: c["ply"] - 1]
            v = reconstruct(private_setup(b, 0), 0, f, h)
            other = {tuple(board) for board in draws(v, 2, 450201 + len(h))}
            tally["distinct_alternatives"] += len(other - {tuple(b)})
        if not changes:
            continue
        c = changes[0]
        k = c["ply"] - 1
        mode = "second" if c["reinforced"] else "first"
        tally[mode + "_games"] += 1
        delta = once["score"] - base["score"]
        tally[mode + "_score"] += delta
        tally[
            mode + ("_better" if delta > 0 else "_worse" if delta < 0 else "_equal")
        ] += 1
        for key, r in (("before", base), ("after", once)):
            counts = cost(b, f, r["events"], k)
            tally.update({key + "_" + name: value for name, value in counts.items()})
        print(
            "turn",
            i + 1,
            f,
            k + 1,
            mode,
            c["search"],
            c["prior"],
            *(r["score"] for r in (base, once, z)),
            len(changes),
        )
    print(tally)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("treatment", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    data = list(paired(args.control, args.treatment))
    summarize(data)
    if args.audit:
        for issue in tactical(data):
            print("short", *issue)
