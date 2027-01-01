"""Pre-screen 140 decisions, then replay each eligible experiment in both seats."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import column
from scripts import column_games as data
from scripts.replan_eval import summary

ev = data.ev


def screen(own, f, h):
    a, b = Memory(own, 0, f), Memory(own[::-1], 1, f ^ 1)
    rows = []
    for t, e in enumerate(h):
        # Cheap necessary conditions, with no outcomes from this move.
        if (
            not e[0]
            and t
            and 9 not in a.board
            and a.board[e[1]] >= 4
            and not a.board[e[2]]
            and h[t - 1][2] >= 25
            and h[t - 1][3] in (0, 1)
        ):
            v = a.decision()
            if b.decision() != v:
                raise ValueError("seat changed the observation")
            old = tuple(e[1:3])
            if q := column.target(v, old):
                start = perf_counter()
                choice = column.inspect(v, old)
                rows.append(
                    {
                        "at": t,
                        "threat": asdict(q),
                        "choice": asdict(choice) if choice else None,
                        "ms": round(1000 * (perf_counter() - start), 2),
                    }
                )
        a.push(e)
        b.push(reverse(e))
    return rows


def groups(rows, h):
    schedules = {}
    for mode in column.RULES:
        turns = tuple(
            r["at"]
            for r in rows
            if r["choice"]
            and r["choice"]["moves"]
            and column.accepts(column.Threat(**r["threat"]), h[r["at"]][1:3], mode)
        )
        if turns:
            schedules.setdefault(turns, []).append(mode)
    return schedules


class Recorder:
    def __init__(self):
        self.actor = ev.web.player.actor
        self.last = None

    def step(self, *args):
        self.last, z = ev.web.player.step(*args)
        return self.last, z


class Trace:
    def __init__(self, rule):
        self.actor = ev.web.player.actor
        self.raw = Recorder()
        self.agent = column.Player(self.raw, rule)
        self.steps = []

    def step(self, own, seat, first, h, state):
        m, z = self.agent.step(own, seat, first, h, state)
        if (state and state.plan) or (z.used and not (state and state.used)):
            self.steps.append(
                (len(h), rotate(self.raw.last, seat), rotate(m, seat), z.plan)
            )
        return m, z


def fork(g, turns, modes):
    b, f, h = g["board"], g["first"], g["events"]
    x, y = (Trace(modes[0]) for _ in range(2))
    line, score = ev.arena.play(x, b, f, 0)
    if (
        ev.arena.play(y, b, f, 1) != (line, score)
        or x.steps != y.steps
        or ev.arena.result(b, f, line) != score
    ):
        raise ValueError("changed trajectory, plan or terminal result")
    if not x.steps:
        if line != h:
            raise ValueError("unscreened effect")
        return {"modes": modes, "blocked": True}
    t, old, m, _ = x.steps[0]
    if (
        t not in turns
        or old != tuple(h[t][1:3])
        or m == old
        or line[:t] != h[:t]
        or tuple(line[t][:4]) != (0, *m, 0)
    ):
        raise ValueError("unexpected intervention")
    steps = [[k, a, m, p.remaining if p else None] for k, a, m, p in x.steps]
    single = score
    tail = None
    if any(a != m for _, a, m, _ in x.steps[1:]):
        # No base plan survived the replacement. After the first change a
        # one-step ablation is exactly 140 without a plan on this prefix.
        prefix = line[: t + 1]
        solo, single = ev.arena.play(ev.web.player, b, f, 0, prefix=prefix)
        if (
            ev.arena.play(ev.web.player, b, f, 1, prefix=prefix) != (solo, single)
            or ev.arena.result(b, f, solo) != single
        ):
            raise ValueError("one-step mismatch")
        tail = solo[t:]
    return {
        "modes": modes,
        "at": t,
        "steps": steps,
        "suffix": line[t:],
        "score": score,
        "single": single,
        "solo": tail,
    }


@torch.no_grad()
def compare(g):
    h = g["events"]
    rows = screen(private_setup(g["board"], 0), g["first"], h)
    forks = [fork(g, times, names) for times, names in groups(rows, h).items()]
    return {
        "group": g["group"],
        "game": g["game"],
        "base": g["score"],
        "rows": rows,
        "forks": forks,
    }


def chosen(r, mode):
    return next(
        (s for s in r["forks"] if mode in s["modes"] and not s.get("blocked")), None
    )


def report(records):
    base = [r["base"] for r in records]

    def wdl(values):
        return [values.count(x) for x in (1, 0.5, 0)]

    print("control", len(base), wdl(base))
    for mode in column.RULES:
        forks = [chosen(r, mode) for r in records]
        print(mode, Counter("follow" if x["solo"] else "first" for x in forks if x))
        for k in ("single", "score"):
            labels = [x[k] if x else y for x, y in zip(forks, base, strict=True)]
            print(mode, k, wdl(labels), summary(labels, base, 4))


def run(paths, output, fresh, workers):
    print("layouts", data.layouts(), flush=True)
    records = []
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for r in pool.map(compare, data.source(paths, fresh)):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            records.append(r)
            if r["forks"]:
                print(
                    r["group"],
                    r["game"],
                    r["base"],
                    [(x["modes"], x.get("single"), x.get("score")) for x in r["forks"]],
                    flush=True,
                )
    report(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
