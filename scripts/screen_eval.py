"""Evaluate a single preventive bomb move and preserve the complete continuation."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.search import camp_screen as screen
from scripts import branch_pairs as pairs

ev = pairs.ev
DISCOVERY = ("145", 86)


def find(actor, own, first, h):
    mem = Memory(own, 0, first)
    for t, e in enumerate(h):
        if t and not e[0] and screen.candidate(mem.board, h[t - 1], e[1:3]):
            v = mem.decision()
            if q := screen.propose(actor, v, tuple(e[1:3])):
                return t, q
        mem.push(e)
    return None


def sample(source, fast):
    if fast:
        seed, n = map(int, fast)
        for i, z in pairs.paired.intent_plain.jobs(source, n, seed):
            yield str(seed), i, z["initial"], z["first"], z["events"], None
    else:
        with source.open() as inp:
            for r in map(json.loads, inp):
                yield (
                    r["group"],
                    r["game"],
                    r["board"],
                    r["first"],
                    r["events"],
                    r["score"],
                )


def batch(jobs):
    rows = []
    active = []
    staged = []
    for group, i, b, f, h, control in jobs:
        y = ev.arena.result(b, f, h)
        if control is not None and control != y:
            raise ValueError("wrong reference score")
        row = {"group": group, "game": i, "base": y}
        rows.append(row)
        hit = find(ev.web.player.actor, private_setup(b, 0), f, h)
        if not hit:
            continue
        t, q = hit
        row["same_piece"] = q.move[0] == h[t][1]
        if control is None:
            runs = pairs.schedule(b, f, h[:t], q.move)
            staged.append((row, b, f, h, t, q, runs))
            active.extend(runs)
            continue
        player = screen.Player(ev.web.player)
        line, score = ev.arena.play(player, b, f, 0)
        if (line, score) != ev.arena.play(player, b, f, 1) or ev.arena.result(
            b, f, line
        ) != score:
            raise ValueError("different physical seats")
        if line == h:
            row["pending"] = True
            continue
        if line[:t] != h[:t] or tuple(line[t][1:3]) != q.move:
            raise ValueError("different intervention")
        row.update(at=t, screen=asdict(q), suffix=line[t:], score=score)
    if active:
        pairs.paired.finish(ev.web.player.actor, active)
        for row, b, f, h, t, q, runs in staged:
            tail, y = pairs.verified(b, f, h[:t], runs)
            row.update(at=t, screen=asdict(q), suffix=tail, score=y)
    return rows


def report(rows, size):
    base = [r["base"] for r in rows]
    y = [r.get("score", r["base"]) for r in rows]
    print(
        len(rows),
        Counter(base),
        Counter(y),
        Counter(
            "played" if "screen" in r else "pending" if "pending" in r else "same"
            for r in rows
        ),
    )
    print(ev.web.stats.report.summary(y, base, size))
    same = [
        v if r.get("same_piece") else r["base"] for r, v in zip(rows, y, strict=True)
    ]
    print(
        "same piece",
        sum(r.get("same_piece", False) and "score" in r for r in rows),
        ev.web.stats.report.summary(same, base, size),
    )


def run(source, output, fast, workers, count):
    jobs = sample(source, fast)
    blocks = iter(lambda: list(islice(jobs, 64 if fast else 4)), [])
    rows = []
    seen = set()
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for part in pool.map(batch, blocks):
            for r in part:
                key = r["group"], r["game"]
                if key in seen:
                    raise ValueError("repeated identifier")
                seen.add(key)
                rows.append(r)
                print(json.dumps(r, separators=(",", ":")), file=out)
                if "at" in r and not fast:
                    print(
                        *key,
                        r["at"] + 1,
                        r["screen"],
                        r["base"],
                        r["score"],
                        flush=True,
                    )
            out.flush()
    if len(rows) != count or (fast and len(rows) != 2 * int(fast[1])):
        raise ValueError("incomplete run")
    report(rows, 2 if fast else 4)
    if not fast and DISCOVERY in seen:
        # Remove all four games with the same opposing formation.
        block = [r for r in rows if r["group"] == "145" and (r["game"] - 1) // 4 == 21]
        if len(block) != 4:
            raise ValueError("partial discovery block")
        print("excluding discovery block")
        report([r for r in rows if r not in block], 4)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fast", nargs=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--count", type=int, required=True)
    return vars(p.parse_args())


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(**arguments())
