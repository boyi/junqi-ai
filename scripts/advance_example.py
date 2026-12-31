"""Force each certified three-turn defence at ply 51 of machine game 139/33."""

import argparse

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import intercept
from junqi.search.advance140 import Promise, State
from scripts import advance_eval as web
from scripts.intercept_study import square

PLY = 51


class Trial:
    def __init__(self, index):
        self.index = index
        self.actor = web.player.actor

    def step(self, own, seat, first, events, pending=None):
        a, state = web.player.step(own, seat, first, events, pending)
        if len(events) != PLY - 1:
            return a, state
        v = reconstruct(own, seat, first, events)
        old = rotate(a, seat)
        if pending != State() or state != State() or old != (30, 5):
            raise ValueError("unexpected original decision or outstanding plan")
        move = sorted(intercept.holds(intercept.Defence(v), v.actions, 3))[self.index]
        # Keep the same two remaining rounds of follow-through as after
        # a certified interception, without assuming an engineer's presence.
        plan = intercept.Plan(v, old, move, (), True)
        return rotate(move, seat), State(None, Promise(v, move, plan), True, False)


@torch.no_grad()
def run(path):
    web.setup()
    games = list(web.ev.jobs([("139", path)]))
    _, i, version, r = games[32]
    if i != 33 or version != "119":
        raise ValueError("expected 139/33")
    b, first, h = r["board"], r["first"], r["events"]
    prefix = h[: PLY - 1]
    v = web.stats.report.observe(private_setup(b, 0), first, prefix)
    choices = sorted(intercept.holds(intercept.Defence(v), v.actions, 3))
    if len(choices) != 4:
        raise ValueError("different number of defences")
    for index, move in enumerate(choices):
        a, swapped = [
            web.ev.arena.play(Trial(index), b, first, seat) for seat in (0, 1)
        ]
        line, y = a
        if (
            a != swapped
            or line[: PLY - 1] != prefix
            or tuple(line[PLY - 1][1:3]) != move
            or web.ev.arena.result(b, first, line) != y
            or (not y and len(line) <= PLY + 5)
        ):
            raise ValueError("invalid continuation")
        print(tuple(map(square, move)), y, len(line), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    run(**vars(p.parse_args()))
