"""Offline single intervention on a masked rear-rail incursion, against a fixed 061."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch
from junqi._engine import moves

from junqi.envs.game import CAMPS, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.safe_replay import alternate
from scripts.search_labels import replay_line

SOURCES = ("hold81", "hold82", "hold83", "hold84")


def retreat(v, old):
    """If a quiet crossing threatens a defender, consider the nearer camp."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal baseline action")
    if v.board[old[1]] or old[1] >= 30 or not v.history:
        return old
    p, i, j, c, *_ = v.history[-1]
    if not (p == 1 and i < 30 and j >= 50 and c == 0 and v.board[j] == -13):
        return old
    # Ranks that can win outright all use ordinary (no railway turn) geometry:
    # an engineer cannot beat a movable defender and a bomb cannot survive.
    occupied = list(v.board)
    occupied[j] = -2
    threatened = {
        t for s, t in moves(occupied, 1) if s == j and t >= 50 and 1 <= v.board[t] <= 9
    }
    choices = [
        (a, b)
        for a, b in v.actions
        if a in threatened and a != old[0] and b in CAMPS and b >= 30 and not v.board[b]
    ]
    if not choices:
        return old
    g = Guard(v, Evidence(v.history))
    if g.danger or g.forced or g.probes or g.wins or g.mates:
        return old
    safe = [
        (a, b)
        for a, b in choices
        if (a, b) in g.allowed and any(combat(x, v.board[a]) == 1 for x in g.known[j])
    ]
    return min(safe, key=lambda h: (abs(j % 5 - h[1] % 5), h), default=old)


def departures(r):
    """Only the first departure of either possible treatment side on this control."""
    seen = set()
    for t in range(1, len(r["events"])):
        _, x, y, c, *_ = r["events"][t - 1]
        if c:
            continue
        p, a, b, q, *_ = r["events"][t]
        if q or p in seen:
            continue
        i, j = rotate((x, y), p)
        old = rotate((a, b), p)
        if i >= 30 or j < 50 or old[1] >= 30:
            continue
        v = decision(r, t)
        m = retreat(v, old)
        if m != old:
            seen.add(p)
            yield t, p, v, old, m


def tasks(folder):
    for name in SOURCES:
        for index, row in enumerate(inputs(folder / (name + ".jsonl"))):
            for f, r in enumerate(row["pair"]):
                for t, p, v, h, m in departures(r):
                    yield [name, index, f, p, t], r, v, h, m


def setup(root):
    global base
    torch.set_num_threads(1)
    base = load_actor(root / "061.pt")


def evaluate(job):
    (key, r, v, h, m), saved = job
    p = key[3]
    b = r["initial"] if not p else [-x for x in reversed(r["initial"])]
    if Simulation(b, v.history).decision() != v or choose(base, v) != h:
        raise ValueError("incorrect baseline")
    variants = set()
    for other, u in alternate(v, Random(883377 + len(v.history))):
        if u != v or retreat(u, h) != m or choose(base, u) != h:
            raise ValueError("hidden-dependent intervention")
        if other != b:
            variants.add(tuple(other))
        if len(variants) == 2:
            break
    if len(variants) != 2:
        raise ValueError("insufficient alternate armies")
    line = saved["line"] if saved is not None else finish(b, v, m, base, base)
    replay_line(b, v, m, line)
    result = {
        "key": key,
        "old": list(h),
        "move": list(m),
        "base": score(r, p),
        "line": line,
    }
    if saved is not None and saved != result:
        raise ValueError("intervention changed")
    return result


def run(root, folder, workers, verify):
    path = folder / "invasion.jsonl"
    jobs = list(tasks(folder))
    saved = records(path) if verify else [None] * len(jobs)
    if not verify:
        path.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for n, row in enumerate(pool.map(evaluate, zip(jobs, saved, strict=True)), 1):
            if not verify:
                append(path, [row])
            print(n, *row["key"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
