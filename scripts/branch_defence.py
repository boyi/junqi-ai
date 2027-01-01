"""Screen first rail cuts, then play actual responses in both seats."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import branch_cut as cut
from scripts import branch_pairs as pairs
from scripts.officer_search import inputs

ev = pairs.ev


def first_cut(b, first, h):
    own = private_setup(b, 0)
    for t, e in enumerate(h):
        if t and not e[0] and h[t - 1][3] == 2 and own[h[t - 1][2]] == 11:
            v = reconstruct(own, 0, first, h[:t])
            if q := cut.propose(ev.web.player.actor, v, tuple(e[1:3])):
                return t, q
    return None


@torch.no_grad()
def batch(jobs):
    active, selected, rows = [], [], []
    for i, r in jobs:
        b, first, h = r["initial"], r["first"], r["events"]
        row = {"game": i, "base": ev.arena.result(b, first, h)}
        rows.append(row)
        hit = first_cut(b, first, h)
        if hit:
            t, q = hit
            runs = pairs.schedule(b, first, h[:t], q.move)
            selected.append((row, r, t, q, runs))
            active.extend(runs)
    pairs.paired.finish(ev.web.player.actor, active)
    for row, r, t, q, runs in selected:
        line, y = pairs.verified(r["initial"], r["first"], r["events"][:t], runs)
        row.update(at=t, cut=asdict(q), suffix=line, score=y)
    return rows


@torch.no_grad()
def compare(job):
    g, i, r, arc = job
    h, y = ev.baseline(r, arc)
    row = {"group": g, "game": i, "base": y}
    b, first = r["board"], r["first"]
    hit = first_cut(b, first, h)
    if not hit:
        return [row]
    t, q = hit
    player = cut.Player(ev.web.player)
    line, score = ev.arena.play(player, b, first, 0)
    if (line, score) != ev.arena.play(player, b, first, 1) or ev.arena.result(
        b, first, line
    ) != score:
        raise ValueError("inconsistent continuation")
    if line == h:
        row["pending"] = True
    elif line[:t] != h[:t] or tuple(line[t][1:3]) != q.move:
        raise ValueError("unexpected change")
    else:
        row.update(at=t, cut=asdict(q), suffix=line[t:], control=h[t:], score=score)
    return [row]


def run(output, fast, archive, runs, workers):
    if fast:
        source, seed, n = fast
        stream = pairs.paired.intent_plain.jobs(Path(source), int(n), int(seed))
        jobs = iter(lambda: list(islice(stream, 128)), [])
    else:
        jobs = ev.data.jobs(archive, runs)
    rows = []
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for batch_rows in pool.map(batch if fast else compare, jobs):
            for r in batch_rows:
                rows.append(r)
                print(json.dumps(r, separators=(",", ":")), file=f)
                if not fast and "cut" in r:
                    print(
                        r["group"],
                        r["game"],
                        r["at"] + 1,
                        r["base"],
                        r["score"],
                        r["cut"],
                        flush=True,
                    )
            f.flush()
    if fast and len(rows) != 2 * int(fast[2]):
        raise ValueError("incomplete sample")
    base = [r["base"] for r in rows]
    y = [r.get("score", r["base"]) for r in rows]
    print(
        len(rows),
        Counter(base),
        Counter(y),
        sum("cut" in r for r in rows),
        sum("pending" in r for r in rows),
    )
    print(ev.web.stats.report.summary(y, base, 2 if fast else 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--fast", nargs=3)
    inputs(p)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
