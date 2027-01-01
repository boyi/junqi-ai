"""Compare a single intervention with playing out the promised defence."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import officer_entry as policy
from scripts import active_eval as ev


def scan(own, first, h):
    """Ignoring all pending commitments can only schedule extra replays."""
    mem = Memory(own, 0, first)
    other = Memory(own[::-1], 1, first ^ 1)
    for t, e in enumerate(h):
        if not e[0] and policy.possible(mem.board, e[1:3], mem.quiet):
            v = mem.decision()
            if v != other.decision():
                raise ValueError("different observations")
            old = tuple(e[1:3])
            if offer := policy.propose(ev.web.player, v, old):
                yield t, v, offer
        mem.push(e)
        other.push(reverse(e))


class Trace:
    def __init__(self, mode):
        self.agent = policy.Player(ev.web.player, mode)
        self.actor = self.agent.actor
        self.trigger = None
        self.continuation = []

    def step(self, own, seat, first, h, state):
        a, s = self.agent.step(own, seat, first, h, state)
        if s.offer and not self.trigger:
            self.trigger = (len(h), s.offer)
        elif state and state.remaining:
            self.continuation.append((len(h), state.remaining, rotate(a, seat)))
        return a, s


def both(r, mode):
    b, first = r["board"], r["first"]
    records = []
    for seat in (0, 1):
        agent = Trace(mode)
        line, y = ev.arena.play(agent, b, first, seat)
        if ev.arena.result(b, first, line) != y:
            raise ValueError("invalid outcome")
        records.append((line, y, agent.trigger, agent.continuation))
    if records[0] != records[1]:
        raise ValueError("rotation changed decision, defence or result")
    return records[0]


@torch.no_grad()
def compare(job):
    g, i, r, arc = job
    h, y = ev.baseline(r, arc)
    out = {"group": g, "game": i, "base": y}
    choices = {t: q for t, _, q in scan(private_setup(r["board"], 0), r["first"], h)}
    if not choices:
        return out
    line, z, trigger, turns = both(r, "cover")
    if not trigger:
        if line != h or z != y:
            raise ValueError("unexplained change")
        out["pending"] = True
        return out
    t, q = trigger
    if choices.get(t) != q or line[:t] != h[:t] or tuple(line[t][1:3]) != q.move:
        raise ValueError("inconsistent offer")
    one, a, seen, tail = both(r, "single")
    if seen != trigger or one[: t + 1] != line[: t + 1] or tail:
        raise ValueError("inconsistent single move")
    # A rejected first offer disables further changes. Hence the full
    # alternative policy is exactly one of the two measured trajectories.
    out.update(
        at=t,
        offer=asdict(q),
        turns=turns,
        control=h[t:],
        single=one[t:],
        cover=line[t:],
        once=a,
        score=z,
        accepted=[m for m in policy.MODES if q.accepts(m)],
    )
    return out


def result(row, mode):
    if mode not in row.get("accepted", ()):
        return row["base"]
    return row["once" if mode == "single" else "score"]


def report(rows):
    base = [r["base"] for r in rows]
    print(
        "140",
        len(base),
        Counter(base),
        "pending",
        sum(r.get("pending", 0) for r in rows),
    )
    for mode in policy.MODES:
        y = [result(r, mode) for r in rows]
        n = sum(mode in r.get("accepted", ()) for r in rows)
        print(mode, n, Counter(y), ev.web.stats.report.summary(y, base, 4))


def run(output, archive, runs, workers):
    rows = []
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for r in pool.map(compare, ev.data.jobs(archive, runs)):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            rows.append(r)
            if "at" in r:
                print(
                    r["group"],
                    r["game"],
                    r["at"] + 1,
                    r["offer"],
                    r["base"],
                    r["once"],
                    r["score"],
                    flush=True,
                )
    report(rows)


def inputs(parser):
    parser.add_argument("--archive", nargs=3, action="append", default=[])
    parser.add_argument("--runs", nargs=2, action="append", default=[])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    inputs(p)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
