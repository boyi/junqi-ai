"""Play a complete 140 versus 061 game in both seats at every possible change."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import outlast as policy
from scripts import active_eval as ev


def scan(own, first, line):
    # Overapproximate by ignoring outstanding plans. Never select based on score.
    left = Memory(own, 0, first)
    right = Memory(own[::-1], 1, 1 - first)
    for t, e in enumerate(line):
        move = tuple(e[1:3])
        if not e[0] and policy.eligible(left.board, left.quiet, move):
            v = left.decision()
            if v != right.decision():
                raise ValueError("different views")
            if policy.propose(ev.web.player.actor, v, move):
                return t
        left.push(e)
        right.push(reverse(e))
    return None


class Trace:
    def __init__(self, accept=None):
        self.player = policy.Player(ev.web.player, accept)
        self.actor = self.player.actor
        self.plan = []
        self.elapsed = []

    def step(self, own, seat, first, h, state):
        start = perf_counter()
        raw, post = self.player.step(own, seat, first, h, state)
        self.elapsed.append(1000 * (perf_counter() - start))
        if post.used and (not state or not state.used or state.plan):
            self.plan.append((len(h), rotate(raw, seat)))
        return raw, post


def replay(b, first, accept=None):
    out, elapsed = [], []
    for seat in (0, 1):
        p = Trace(accept)
        h, y = ev.arena.play(p, b, first, seat)
        if ev.arena.result(b, first, h) != y:
            raise ValueError("invalid final score")
        out.append((h, y, p.plan))
        elapsed.extend(p.elapsed)
    if out[0] != out[1]:
        raise ValueError("different replays")
    return *out[0], max(elapsed)


@torch.no_grad()
def compare(row):
    b, f, h, y = (row[k] for k in ("board", "first", "events", "score"))
    if ev.arena.result(b, f, h) != y:
        raise ValueError("invalid control")
    r = {"group": row["group"], "game": row["game"], "base": y}
    own = private_setup(b, 0)
    start = scan(own, f, h)
    if start is None:
        return r
    line, score, plan, ms = replay(b, f)
    r.update(start=start, peak=round(ms, 2))
    if line == h:
        if score != y or plan:
            raise ValueError("unexpected intervention")
        return r
    t, m = plan[0]
    if t < start or h[:t] != line[:t] or line[t][1:3] == h[t][1:3]:
        raise ValueError("wrong fork")
    v = reconstruct(own, 0, f, h[:t])
    q = policy.propose(ev.web.player.actor, v, tuple(h[t][1:3]))
    if not q or q.move != m:
        raise ValueError("unreproducible choice")
    mobility = ev.mobility(own, f, line, t)
    if any(n < 2 for n in mobility) or (len(line) <= t + 4 and not score):
        raise ValueError("failed to protect both pieces")
    r.update(
        at=t,
        offer=asdict(q),
        before=ev.mobility(own, f, h, t),
        after=mobility,
        score=score,
        suffix=line[t:],
        plan=plan,
    )
    return r


def run(source, output, workers):
    seen = set()
    with (
        source.open() as f,
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        count = 0
        for n, r in enumerate(pool.map(compare, map(json.loads, f)), 1):
            k = r["group"], r["game"]
            if k in seen:
                raise ValueError("duplicate game")
            seen.add(k)
            count += int("at" in r)
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            if n % 32 == 0:
                print("games, interventions", n, count, flush=True)
    if not seen:
        raise ValueError("empty controls")
    print(len(seen), count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
