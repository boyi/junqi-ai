"""First direct flag approach and a one-turn delay on the same referee board."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import encode
from junqi.search import delayed_entry as policy
from scripts import active_eval as ev
from scripts import intent_plain

POOLS = {"train": (4500122, 12288), "dev": (4500137, 1024), "held": (4502137, 2048)}


def scan(actor, own, first, h, quiet):
    mem = Memory(own, 0, first)
    back = Memory(own[::-1], 1, first ^ 1)
    for t, e in enumerate(h):
        m = tuple(e[1:3])
        if (
            e[0] == 0
            and -12 in mem.board
            and mem.quiet < 65
            and (
                not mem.board[m[1]]
                if quiet
                else policy.eligible(mem.board, mem.quiet, m)
            )
        ):
            v = mem.decision()
            if v != back.decision():
                raise ValueError("different private view")
            offer = (policy.accelerate if quiet else policy.propose)(actor, v, m)
            if offer:
                yield t, v, offer
        mem.push(e)
        back.push(reverse(e))


def labels(line, score):
    first = line[0]
    taken = (
        len(line) > 1
        and first[3] in (0, 1)
        and line[1][2] == first[2]
        and line[1][3] in (1, 3)
    )
    return [
        score,
        int(first[3] == 1),
        int(taken),
        int(score == 1 and len(line) <= 7 and line[-1][3] == 4),
    ]


class Branch:
    """A physical seat, two separate memories. The actor sees only the next mover's."""

    def __init__(self, b, first, prefix, move, seat):
        self.seat = seat
        b = [-x for x in reversed(b)] if seat else b
        first ^= seat
        self.game = Game(b, first)
        self.memory = [Memory(private_setup(b, p), p, first) for p in (0, 1)]
        self.line = []
        for e in prefix:
            self.push(rotate(e[1:3], seat))
            if self.line[-1] != e:
                raise ValueError("prefix mismatch")
        self.line.clear()
        self.push(rotate(move, seat))

    def push(self, m):
        e = self.game.step(m)
        for mem in self.memory:
            mem.push(e)
        self.line.append(list(reverse(e)) if self.seat else e)

    def live(self):
        return not self.game.is_terminal()

    def decision(self):
        return self.memory[self.game.current_player()].decision()

    def step(self, m):
        self.push(rotate(m, self.game.current_player()))

    def result(self):
        if self.live():
            raise ValueError("unfinished branch")
        return self.line, (1 + self.game.get_rewards()[self.seat]) / 2


def finish(actor, branches):
    active = [s for s in branches if s.live()]
    while active:
        views = [s.decision() for s in active]
        indices = actor(encode(views, informed=True)).argmax(1).tolist()
        for s, v, i in zip(active, views, indices, strict=True):
            s.step(v.actions[i])
        active = [s for s in active if s.live()]


@torch.no_grad()
def batch(args):
    jobs, quiet = args
    actor = ev.web.player.actor
    branches, selected, results = [], [], []
    for i, r in jobs:
        b, first, h = r["initial"], r["first"], r["events"]
        y = ev.arena.result(b, first, h)
        rec = {"game": i, "base": y}
        results.append(rec)
        hit = next(scan(actor, private_setup(b, 0), first, h, quiet), None)
        if not hit:
            continue
        t, v, c = hit
        rec.update(at=t, offer=asdict(c), x=policy.features(actor, v, c), quiet=quiet)
        rec["wait" if quiet else "direct"] = labels(h[t:], y)
        change = c.attack if quiet else c.wait
        a, z = [Branch(b, first, h[:t], change, seat) for seat in (0, 1)]
        branches.extend((a, z))
        selected.append((rec, r, a, z))
    finish(actor, branches)
    for rec, r, a, z in selected:
        line, y = a.result()
        h = r["events"][: rec["at"]] + line
        if (line, y) != z.result() or y != ev.arena.result(r["initial"], r["first"], h):
            raise ValueError("inconsistent paired referee")
        rec["direct" if quiet else "wait"] = labels(line, y)
        rec["suffix"] = line
    return results


def groups(source, split, quiet):
    seed, n = POOLS[split]
    jobs = intent_plain.jobs(source, n, seed)
    while block := list(islice(jobs, 128)):
        yield block, quiet


def run(source, output, split, workers, quiet):
    total = hits = 0
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for block in pool.map(batch, groups(source, split, quiet)):
            for rec in block:
                total += 1
                hits += int("at" in rec)
                print(json.dumps(rec, separators=(",", ":")), file=f)
            f.flush()
            if total % 2048 == 0:
                print(split, total, hits, flush=True)
    if total != 2 * POOLS[split][1]:
        raise ValueError("wrong sample size")
    print(split, total, hits)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=tuple(POOLS))
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
