"""Screen all masked decisions. Re-run every possible intervention from the opening."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.models.flag_signal import draws
from junqi.search import tempo205 as policy
from junqi.search.advance140 import State
from scripts import archive204, fresh204, fresh205, study205
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending


def archive(path):
    yield from archive204.sources(path)
    for (key, b, f, h, y), _ in fresh204.read(path / "204" / "fresh"):
        yield (204, *key), b, f, h, y


def offer(v, old):
    return policy.choose(v, old, State())


def confirm(v, old, choice, b, f, prefix):
    for army in [b, *draws(v, 2, 20500 + len(prefix))]:
        for args in unchanged(v, army, f, prefix):
            if offer(policy.reconstruct(*args), old) != choice:
                raise ValueError("choice depends on the seat or a hidden assignment")
    u = policy.mirror(v)
    other = offer(u, policy.action(old))
    if isinstance(choice, policy.four.Plan):
        if other is None or policy.action(other.move) != choice.move:
            raise ValueError("asymmetric recall")
        expected = {
            (*policy.action((i, j)), s): policy.action(a)
            for (i, j, s), a in choice.answers.items()
        }
        if expected != other.answers:
            raise ValueError("asymmetric follow-up")
    elif policy.action(choice) != other:
        raise ValueError("asymmetric shelter")


def screen(job, counts):
    _key, b, f, h, _ = job
    hits = {}
    for k, v, old in archive204.decisions(b, f, h):
        if not policy.screening(v, old):
            continue
        kind = "contact" if v.board[old[1]] else "quiet"
        counts[kind] += 1
        choice = offer(v, old)
        if choice is None:
            continue
        confirm(v, old, choice, b, f, h[:k])
        move = choice.move if isinstance(choice, policy.four.Plan) else choice
        narrow = kind == "contact" or policy.vacant(v)
        hits[k] = (kind, move, narrow)
        counts["vacant"] += int(narrow)
        counts["possible_" + kind] += 1
    return hits


def run(task):
    (key, b, f, h, y), hits = task
    results = {}
    for mode in study205.MODES[1:]:
        if mode in ("once", "hold") and all(
            kind == "contact" for kind, _, _ in hits.values()
        ):
            continue

        if mode == "vacant" and not any(hit[2] for hit in hits.values()):
            continue

        def make(mode=mode):
            return policy.Player(player(), mode), player()

        line, z, *_ = games.verified(b, f, make)
        if line == h:
            if z != y:
                raise ValueError("unchanged game changed score")
            continue
        k = next(i for i, (a, m) in enumerate(zip(h, line)) if a != m)
        if k not in hits or tuple(line[k][1:3]) != hits[k][1]:
            raise ValueError("unexplained first change")
        results[mode] = {
            "ply": k + 1,
            "kind": hits[k][0],
            "tail": line[k:],
            "score": z,
            "ending": ending(b, f, line),
        }
    print(
        key,
        len(hits),
        y,
        [(m, r["ply"], r["score"]) for m, r in results.items()],
        flush=True,
    )
    return {"key": key, "results": results}


def report(jobs, out, scheduled):
    rows = {}
    with out.open() as src:
        for (job, _), r in zip(scheduled, map(json.loads, src), strict=True):
            key, b, f, h, _ = job
            if list(key) != r["key"] or key in rows:
                raise ValueError("mismatched replay")
            for fork in r["results"].values():
                line = h[: fork["ply"] - 1] + fork["tail"]
                if (
                    games.ev.arena.result(b, f, line) != fork["score"]
                    or ending(b, f, line) != fork["ending"]
                ):
                    raise ValueError("wrong replay result")
            rows[key] = r["results"]
    scores = []
    for key, _, _, _, y in jobs:
        trials = rows.get(key, {})
        scores.append(
            [trials[m]["score"] if m in trials else y for m in study205.MODES]
        )
    a = np.asarray(scores)
    print("totals", study205.MODES, a.sum(axis=0))
    for i, j in ((1, 0), (2, 0), (3, 0), (3, 2), (4, 0), (4, 3)):
        d = a[:, i] - a[:, j]
        blocks = d.reshape(-1, 4).mean(axis=1)
        rng = np.random.default_rng(205)
        ci = np.quantile(
            rng.choice(blocks, (10000, len(blocks))).mean(axis=1), [0.025, 0.975]
        )
        print(i, j, Counter(d.tolist()), d.sum(), d.mean(), ci)


def audit(jobs, out, workers):
    counts = Counter()
    scheduled = []
    for job in jobs:
        hits = screen(job, counts)
        if hits:
            scheduled.append((job, hits))
    print(len(jobs), counts, "to replay", len(scheduled), flush=True)
    games.write(out, workers, run, scheduled)
    report(jobs, out, scheduled)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    source = archive if args.archive else fresh205.read
    audit(list(source(args.source)), args.out, args.workers)
