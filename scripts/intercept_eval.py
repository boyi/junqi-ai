"""Paired complete games. Forecasts see only the acting player's observation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import intercept as policy
from scripts import partition_eval as pe

arena = pe.arena


def describe(p):
    return {
        "at": len(p.root.history),
        "old": p.old,
        "move": p.move,
        "raids": p.raids,
        "full": p.full,
    }


class Player:
    def __init__(self, mode):
        if mode not in ("full", "stage", "rolling", "guarded", "prefer", "escape"):
            raise ValueError("unknown policy")
        self.base = pe.controller("119")
        self.actor = self.base.actor
        self.mode = mode
        self.actions = []
        self.pending = None

    def step(self, own, seat, first, h, state=None):
        a, post = self.base.step(own, seat, first, h, state)
        n = len(h)
        v = reconstruct(own, seat, first, h)
        old = rotate(a, seat)
        free = pe.free(state, n) and pe.free(post, n)
        if self.pending:
            before, move, due = self.pending
            if (
                len(before.history) + 2 != n
                or v.history[:-2] != before.history
                or v.history[-2][:3] != (0, *move)
                or v.history[-1][0] != 1
                or policy.opening(v) != policy.opening(before)
            ):
                raise ValueError("changed pending view")
            depth = (
                due.remaining(v.history[-1]) if isinstance(due, policy.Plan) else due
            )
            # Even the conditional plan guarantees two more turns, so
            # renewing it cannot shorten any outstanding commitment.
            if self.mode == "rolling" and free:
                plan = policy.propose(self.actor, v, old)
                if plan:
                    self.actions.append(describe(plan))
                    self.pending = (v, plan.move, plan)
                    return rotate(plan.move, seat), post
            chosen = policy.finish(self.actor, v, old, depth)
            self.pending = (v, chosen, 1) if depth == 2 else None
            self.actions.append({"at": n, "old": old, "move": chosen, "depth": depth})
            return rotate(chosen, seat), post if old == chosen else state
        if free:
            p = policy.propose(
                self.actor,
                v,
                old,
                full_only=self.mode == "full",
                guarded=self.mode == "guarded",
                prefer_safe=self.mode in ("prefer", "escape"),
            )
            if p:
                self.actions.append(describe(p))
                self.pending = (v, p.move, p)
                return rotate(p.move, seat), post
            if self.mode == "escape" and self.actions:
                move = policy.escape(v, old)
                if move:
                    self.actions.append(
                        {"at": n, "move": move, "old": old, "escape": True}
                    )
                    return rotate(move, seat), post
        return a, post


def scan(actor, r):
    own, first = private_setup(r["board"], 0), r["first"]
    red = Memory(own, 0, first)
    black = Memory(own[::-1], 1, first ^ 1)
    for i, e in enumerate(r["events"]):
        if e[0] == 0:
            v = red.decision()
            if v != black.decision():
                raise ValueError("different baseline views")
            if policy.propose(actor, v, tuple(e[1:3])):
                return i
        red.push(e)
        black.push(reverse(e))
    return None


def play(r, mode, start):
    b, first, h = r["board"], r["first"], r["events"]
    both = []
    for seat in (0, 1):
        p = Player(mode)
        line, y = arena.play(p, b, first, seat)
        if arena.result(b, first, line) != y:
            raise ValueError("wrong score")
        if not p.actions and line != h:
            raise ValueError("baseline drift")
        for z in p.actions:
            t = z["at"]
            if tuple(line[t][1:3]) != z["move"]:
                raise ValueError("different move")
            turns = z.get("depth", 1)
            if "raids" in z:
                turns = 2
                if z["full"] or (
                    t + 1 < len(line)
                    and not line[t + 1][3]
                    and tuple(line[t + 1][1:3]) in z["raids"]
                ):
                    turns = 3
            if y == 0 and len(line) <= t + 2 * turns:
                raise ValueError("lost inside promised horizon")
        both.append((line, y, p.actions))
    if both[0] != both[1]:
        raise ValueError("different decisions or outcomes after rotation")
    line, y, actions = both[0]
    row = {"score": y, "actions": actions}
    if actions:
        t = actions[0]["at"]
        if t < start or h[:t] != line[:t] or tuple(h[t][1:3]) != actions[0]["old"]:
            raise ValueError("bad first change")
        row["suffix"] = line[t:]
    return row


@torch.no_grad()
def renew(r, row):
    stage = row["stage"]
    actions = stage["actions"]
    if actions:
        h = r["events"][: actions[0]["at"]] + stage["suffix"]
        own = private_setup(r["board"], 0)
        actor = pe.controller("119").actor
        for z in actions:
            if "depth" in z:
                v = reconstruct(own, 0, r["first"], h[: z["at"]])
                if policy.propose(actor, v, tuple(z["old"])):
                    return play(r, "rolling", row["start"])
    return stage


def protect(r, row):
    # Removing options leaves the winner unchanged unless it is removed.
    stage = row["stage"]
    if stage["actions"]:
        h = r["events"][: stage["actions"][0]["at"]] + stage["suffix"]
        own = private_setup(r["board"], 0)
        for z in stage["actions"]:
            if "raids" in z:
                v = reconstruct(own, 0, r["first"], h[: z["at"]])
                if tuple(z["move"]) in policy.Defence(v).guard.hangs:
                    return play(r, "guarded", row["start"])
    return stage


def prefer(r, row):
    # Guarded drops every hanging option. If it never changed stage's
    # plans, moving those options down within each tier cannot matter.
    if row["guarded"] == row["stage"]:
        return row["stage"]
    return play(r, "prefer", row["start"])


def escape(r, row):
    preferred = row["prefer"]
    occupied = {z["at"] for z in preferred["actions"]}
    if occupied:
        h = r["events"][: min(occupied)] + preferred["suffix"]
        own = private_setup(r["board"], 0)
        for t in range(min(occupied) + 2, len(h), 2):
            if t not in occupied:
                v = reconstruct(own, 0, r["first"], h[:t])
                if policy.escape(v, tuple(h[t][1:3])):
                    return play(r, "escape", row["start"])
    return preferred


@torch.no_grad()
def evaluate(job):
    g, i, version, r = job
    if version != "119":
        raise ValueError("expected a 119 control")
    actor = pe.controller(version).actor
    row = {"group": g, "game": i, "base": r["score"]}
    start = scan(actor, r)
    if start is not None:
        row["start"] = start
        row["stage"] = play(r, "stage", start)
        # Both policies prefer a universal cover. They are identical until
        # a first conditional plan. Reuse only when that never happened.
        weaker = any(z.get("full") is False for z in row["stage"]["actions"])
        row["full"] = play(r, "full", start) if weaker else row["stage"]
        row["rolling"] = renew(r, row)
        row["guarded"] = protect(r, row)
        row["prefer"] = prefer(r, row)
        row["escape"] = escape(r, row)
    return row


def jobs(runs):
    yield from pe.ev.jobs(pe.ev.datasets(runs))


def run(output, runs, workers):
    arena.search.setup()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for row in pool.map(evaluate, jobs(runs)):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if "stage" in row or row["game"] % 32 == 0:
                print(
                    row["group"],
                    row["game"],
                    row["base"],
                    *[
                        row[k]["score"]
                        for k in (
                            "full",
                            "stage",
                            "rolling",
                            "guarded",
                            "prefer",
                            "escape",
                        )
                        if k in row
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
