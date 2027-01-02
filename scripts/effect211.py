"""Recompute all public proposals. Compare the terminal scores by initial layout."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from junqi.envs.game import private_setup
from junqi.search import exchange211 as policy
from scripts import archive204, audit211, field211
from scripts.fresh198 import games, player
from scripts.last192 import ending

NAMES = ("base", *policy.MODES)


def check_timing(job, eligible, ply):
    if not eligible:
        if ply is not None:
            raise ValueError("unexpected intervention")
        return
    _, b, f, h, _ = job
    own = private_setup(b, 0)
    pending = None
    for k, e in enumerate(h[: max(eligible)]):
        if e[0]:
            continue
        actual, post = player().step(own, 0, f, h[:k], pending)
        if tuple(actual) != tuple(e[1:3]):
            raise ValueError("control replay changed")
        if (
            k + 1 in eligible
            and policy.free(pending)
            and isinstance(post, policy.State)
            and policy.free(post)
        ):
            if k + 1 != ply:
                raise ValueError("missed first opportunity")
            return
        pending = post
    if ply is not None:
        raise ValueError("overrode a live plan")


def replay(job, row, stats):
    key, b, f, h, y = job
    if list(key) != row["key"] or row["base"] != y or f != key[1] ^ key[2]:
        raise ValueError("misaligned control")
    pool = {}
    actor = player().actor
    for k, v, m in archive204.decisions(b, f, h):
        replies = policy.replies(v, m)
        if not replies:
            continue
        stats["targets"] += 1
        stats["certificates"] += audit211.certificate(v, m, replies)
        if all(r.recoverable for r in replies):
            stats["support"] += 1
        if h[k][3] == 1:
            stats["won"] += 1
            if k + 1 < len(h) and h[k + 1][2] == m[1] and h[k + 1][3] in (1, 3):
                stats["removed"] += 1
        q = policy.propose(actor, v, m)
        if q is not None:
            stats["rechecked"] += audit211.safe(v, m, q)
            pool[k + 1] = (v, m, q)
    if list(pool) != row["eligible"]:
        raise ValueError("incorrect screening")
    stats["eligible"] += len(pool)
    ply = row.get("ply")
    check_timing(job, pool, ply)
    paths = {"base": h}
    if ply is None:
        if set(row) != {"key", "base", "eligible"}:
            raise ValueError("unexplained result")
        return dict.fromkeys(NAMES, h)
    v, m, q = pool[ply]
    if row["offer"] != json.loads(json.dumps(asdict(q))):
        raise ValueError("changed proposal")
    scores = policy.compare(actor, v, m, q)
    if row["scores"] != list(map(list, scores)) or row["profiles"] not in (0, 1, 2):
        raise ValueError("changed simulation")
    stats["triggers"] += 1
    stats["profiles"] += row["profiles"]
    stats["varied"] += bool(row["profiles"])
    for mode, index in zip(policy.MODES, (1, policy.pick(scores)), strict=True):
        if not index:
            if mode in row:
                raise ValueError("incorrectly accepted")
            paths[mode] = h
            continue
        data = row[mode]
        tail = data["tail"]
        if (
            data["index"] != index
            or not tail
            or tuple(tail[0][1:3]) != q.options[index - 1]
        ):
            raise ValueError("incorrect branch")
        path = h[: ply - 1] + tail
        if (
            ending(b, f, path) != data["end"]
            or games.ev.arena.result(b, f, path) != data["score"]
        ):
            raise ValueError("bad ending")
        paths[mode] = path
        stats[mode] += 1
    if policy.pick(scores) == 1 and paths["prior"] != paths["search"]:
        raise ValueError("same choice, different continuation")
    return paths


def statistics(groups):
    if not groups or any(set(g) != set(product(range(2), repeat=2)) for g in groups):
        raise ValueError("unpaired observations")
    a = np.array([list(g.values()) for g in groups])
    sample = np.random.default_rng(211).integers(len(a), size=(10000, len(a)))
    out = {}
    for i, j in ((1, 0), (2, 0), (2, 1)):
        delta = a[:, :, i] - a[:, :, j]
        blocks = delta.mean(axis=1)
        lo, hi = np.quantile(blocks[sample].mean(axis=1), [0.025, 0.975])
        out[f"{NAMES[i]}-{NAMES[j]}"] = [
            int((delta > 0).sum()),
            int((delta < 0).sum()),
            float(delta.sum()),
            *[round(float(x) * 100, 3) for x in (blocks.mean(), lo, hi)],
        ]
    return out


def report(source, path, dev):
    stats = Counter()
    groups = defaultdict(dict)
    counts = {n: Counter() for n in NAMES}
    with path.open() as stream:
        for job, row in zip(source, map(json.loads, stream), strict=True):
            (n, f, s), *_, y = job
            paths = replay(job, row, stats)
            results = []
            for name in NAMES:
                score = row[name]["score"] if name in row and name != "base" else y
                counts[name][score] += 1
                results.append(score)
            if (f, s) in groups[n]:
                raise ValueError("duplicate role")
            groups[n][f, s] = results
            if len(set(results)) > 1:
                print(
                    job[0],
                    row["ply"],
                    results,
                    [len(paths[m]) for m in NAMES],
                    flush=True,
                )
    expected = 144 if dev else 72
    if sorted(groups) != list(range(1, expected + 1)):
        raise ValueError("incomplete groups")
    rows = [groups[i] for i in sorted(groups)]
    return {
        "stats": stats,
        "counts": counts,
        "overall": statistics(rows),
        "batches": [statistics(rows[i : i + 36]) for i in range(0, expected, 36)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            report(field211.source(a.source, a.dev), a.results, a.dev), sort_keys=True
        )
    )
