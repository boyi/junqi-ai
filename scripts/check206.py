"""Independent games, archived originals and matched 205 continuations."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from junqi._engine import extended_defence

from junqi.models.flag_signal import draws
from junqi.search import press206 as p
from scripts import archive204, audit206, fresh206, study205
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix


def studies(path):
    with path.open() as stream:
        for (key, b, f, h), row in zip(
            study205.schedule(), map(json.loads, stream), strict=True
        ):
            ref = row["results"]["vacant"]
            line = h + ref["tail"]
            if (
                row["key"] != list(key)
                or games.ev.arena.result(b, f, line) != ref["score"]
            ):
                raise ValueError("different 205 continuation")
            yield key, b, f, line, ref["score"]


def inspect(job, counts):
    key, b, f, h, _ = job
    start = 125 if isinstance(key[0], str) else 0
    hits = {}
    for k, v, m in archive204.decisions(b, f, h):
        if k < start:
            continue
        counts["decisions"] += 1
        if p.last(v, m):
            counts["alone"] += 1
            d = p.Defence(v)
            if extended_defence(v.board, d.masks, v.quiet, m, 3, False, 45000):
                counts["forced"] += 1
        r = p.choose(v, m)
        if not r:
            continue
        counts["race" if r.conditional else "pressure"] += 1
        if p.choose(p.mirror(v), p.action(m)) != replace(r, move=p.action(r.move)):
            raise ValueError("asymmetric proposal")
        for a in [b, *draws(v, 2, 20610 + k)]:
            for args in unchanged(v, a, f, h[:k]):
                if p.choose(p.reconstruct(*args), m) != r:
                    raise ValueError("opponent identity changed proposal")
        hits[k] = r
    return hits


def trial(item):
    (key, b, f, h, y), hits = item
    study = isinstance(key[0], str)
    row = {"key": key, "base": y}
    for mode in ("race", "both"):
        if mode == "race" and not any(r.conditional for r in hits.values()):
            continue

        def make(mode=mode):
            if study:
                bot = p.Player(p.tempo205.Player(player()), pressure=mode == "both")
                return Prefix(bot, h[:125], 0), Prefix(player(), h[:125], 1)
            return p.Player(player(), pressure=mode == "both"), player()

        line, z, *_ = games.verified(b, f, make)
        if line == h:
            if z != y:
                raise ValueError("same game changed result")
            continue
        k = next(i for i, (a, e) in enumerate(zip(h, line)) if a != e)
        if k not in hits or hits[k].move != tuple(line[k][1:3]):
            raise ValueError("unexplained intervention")
        row[mode] = {
            "ply": k + 1,
            "score": z,
            "ending": ending(b, f, line),
            "tail": line[k:],
        }
        print(key, mode, k + 1, y, z, len(line), flush=True)
    return row


def report(source, jobs, out):
    results = {}
    with out.open() as stream:
        for ((key, b, f, h, y), _), r in zip(
            jobs, map(json.loads, stream), strict=True
        ):
            if list(key) != r["key"] or key in results or r["base"] != y:
                raise ValueError("wrong reference")
            for mode in ("race", "both"):
                if mode not in r:
                    continue
                fork = r[mode]
                line = h[: fork["ply"] - 1] + fork["tail"]
                if (
                    games.ev.arena.result(b, f, line) != fork["score"]
                    or ending(b, f, line) != fork["ending"]
                ):
                    raise ValueError("bad outcome")
            results[key] = r
    for mode in ("race", "both"):
        totals = Counter()
        for key, _, _, _, y in source:
            fork = results.get(key, {}).get(mode)
            totals[(y, fork["score"] if fork else y)] += 1
        print(mode, totals, sum((b - a) * n for (a, b), n in totals.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("archive", "study", "fresh"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    read = {"archive": audit206.archived, "study": studies, "fresh": fresh206.read}[
        args.kind
    ]
    source = list(read(args.source))
    counts = Counter()
    jobs = [(j, r) for j in source if (r := inspect(j, counts))]
    print(len(source), len(jobs), counts, flush=True)
    games.write(args.out, args.workers, trial, jobs)
    report(source, jobs, args.out)
