"""Compare 119, 139 escape and two last-defender policies in both seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import reserve
from scripts import intercept_report as report

ev = report.ev
arena = ev.arena


def describe(plan):
    return {
        "replaced": plan.old,
        "move": plan.move,
        "strict": plan.strict(),
        "before": plan.before.cost(),
        "after": plan.after.cost(),
    }


class Player(ev.Player):
    def __init__(self, flexible, renew=False, early=False):
        super().__init__("escape")
        self.flexible = flexible
        self.waiting = renew or early
        self.early = early
        self.diverged = False

    def step(self, own, seat, first, h, state=None):
        n = len(h)
        k = len(self.actions)
        a, post = super().step(own, seat, first, h, state)
        follow = self.actions[-1] if len(self.actions) > k else None
        if follow and "depth" not in follow:
            return a, post
        if self.waiting and not follow:
            return a, post
        if not (ev.pe.free(state, n) and ev.pe.free(post, n)):
            return a, post
        v = reconstruct(own, seat, first, h)
        old = rotate(a, seat)
        plan = reserve.propose(self.actor, v, old, k > 0)
        if not plan:
            return a, post
        if not plan.strict():
            self.diverged = True
            if not self.flexible:
                return a, post
        if self.waiting:
            if not self.early and plan.after.gaps:
                return a, post
            self.waiting = False
        if not follow:
            follow = {"at": n, "old": old}
            self.actions.append(follow)
        follow.update(describe(plan))
        # Both lists certify at least two turns from here. Any pending
        # promise from the previous move is at most two turns.
        self.pending = (v, plan.move, plan)
        return rotate(plan.move, seat), post


def scan(actor, r, h, base):
    nodes = {z["at"]: z for z in base["actions"]} if base else {}
    own, first = private_setup(r["board"], 0), r["first"]
    red = Memory(own, 0, first)
    black = Memory(own[::-1], 1, first ^ 1)
    warned = False
    for t, e in enumerate(h):
        if e[0] == 0:
            v = red.decision()
            if v != black.decision():
                raise ValueError("baseline rotation")
            if (t not in nodes or "depth" in nodes[t]) and reserve.propose(
                actor, v, tuple(e[1:3]), warned
            ):
                return t
            warned |= t in nodes
        red.push(e)
        black.push(reverse(e))
    return None


def play(r, h, start, flexible, *, renew=False, early=False):
    both = []
    for seat in (0, 1):
        player = Player(flexible, renew, early)
        line, y = arena.play(player, r["board"], r["first"], seat)
        if y != arena.result(r["board"], r["first"], line):
            raise ValueError("wrong result")
        both.append((line, y, player.actions, player.diverged))
    if both[0] != both[1]:
        raise ValueError("rotation changed play")
    line, y, actions, diverged = both[0]
    first = next((z for z in actions if "replaced" in z), None)
    if not first:
        if line != h:
            raise ValueError("baseline drift")
        return None, diverged
    t = first["at"]
    if t < start or h[:t] != line[:t] or tuple(h[t][1:3]) != first["replaced"]:
        raise ValueError("different prefix")
    return {
        "score": y,
        "actions": actions,
        "suffix": line[actions[0]["at"] :],
    }, diverged


@torch.no_grad()
def evaluate(job):
    g, i, version, r = job
    if version != "119":
        raise ValueError("expected 119")
    actor = ev.pe.controller(version).actor
    start = ev.scan(actor, r)
    base = ev.play(r, "escape", start) if start is not None else None
    row = {"group": g, "game": i, "base": r["score"], "escape": base}
    # JSON normalizes tuples before comparing against saved events.
    h = report.line(r, json.loads(json.dumps(base)))
    t = scan(actor, r, h, base)
    if t is not None:
        item, diverged = play(r, h, t, True)
        row["flex"] = item
        row["strict"] = play(r, h, t, False)[0] if diverged else item
    return row


def run(output, runs, workers):
    arena.search.setup()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for row in pool.map(evaluate, ev.jobs(runs)):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if row.get("escape") or row.get("flex") or row["game"] % 32 == 0:
                print(
                    row["group"],
                    row["game"],
                    row["base"],
                    *[
                        (row.get(k) or {}).get("score")
                        for k in ("escape", "strict", "flex")
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
