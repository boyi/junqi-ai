"""Independent, post-hoc flag conversion. Never combined with the terminal ballot."""

import argparse
from dataclasses import dataclass

import torch

from junqi.envs.game import Action, Memory, private_setup, reconstruct, rotate
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import terminal_eval as ev
from scripts.window_finish import convert


@dataclass(frozen=True)
class TakeFlag:
    move: Action


def finish(v, old):
    """Use the exact single-reply check when coarse movement masks miss a win."""
    new = convert(v, old)
    if new == old:
        return None
    known = Guard(v, Evidence(v.history)).known
    (flag,) = [x for x, ranks in known.items() if ranks == {12}]
    return new, TakeFlag((new[1], flag))


class Trial:
    def __init__(self, player):
        self.player, self.actor = player, player.actor
        self.change = None

    def step(self, own, side, first, events, state=None):
        v = reconstruct(own, side, first, events)
        if isinstance(state, TakeFlag):
            if state.move not in Guard(v, Evidence(v.history)).wins:
                raise ValueError("certified flag capture disappeared")
            return rotate(state.move, side), None
        m, post = self.player.step(own, side, first, events, state)
        old = rotate(m, side)
        change = finish(v, old)
        if change is None:
            return m, post
        new, plan = change
        self.change = len(events), old, new, plan.move
        return rotate(new, side), plan


def screen(own, first, events):
    mem = Memory(own, 0, first)
    for t, e in enumerate(events):
        if e[0] == 0:
            old = tuple(e[1:3])
            change = finish(mem.decision(), old)
            if change is not None:
                new, plan = change
                return t, old, new, plan.move
        mem.push(e)
    return None


def verify(row, version, expected):
    t, _, new, attack = expected
    pair = []
    for seat in (0, 1):
        base, head = ev.arena.controller(version)
        player = ev.arena.plan.Trial(base, "early", head).fresh()
        trial = Trial(player)
        h, score = ev.arena.play(trial, row["board"], row["first"], seat)
        if (
            trial.change != expected
            or h[:t] != row["events"][:t]
            or tuple(h[t][1:3]) != new
            or len(h) > t + 3
            or (len(h) == t + 3 and tuple(h[t + 2][1:3]) != attack)
            or score != 1
            or ev.arena.result(row["board"], row["first"], h) != score
        ):
            raise ValueError("expected a verified win within one reply")
        pair.append(h)
    if pair[0] != pair[1]:
        raise ValueError("flag conversion changed after rotation")
    return pair[0]


def conversions(groups):
    for g, (version, data, _) in groups.items():
        for i, row in enumerate(data, 1):
            own = private_setup(row["board"], 0)
            change = screen(own, row["first"], row["events"])
            if change is not None:
                yield g, i, row, own, change, verify(row, version, change)


@torch.no_grad()
def run(runs):
    ev.arena.search.setup()
    groups = ev.datasets(runs)
    changed = 0
    for g, i, row, _, (t, old, new, attack), line in conversions(groups):
        changed += 1
        print(g, i, t + 1, old, new, attack, row["score"], "to 1", line[t:], flush=True)
    print("games", sum(len(data) for _, data, _ in groups.values()), "changes", changed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    ev.inputs(p)
    run(**vars(p.parse_args()))
