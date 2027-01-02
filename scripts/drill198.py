"""A matched pair of histories. Only one route proves the identity of the raider."""

import argparse
from pathlib import Path
from random import Random

from junqi._engine import Game

from junqi.envs.game import CAMPS, bucket, private_setup, reconstruct, rotate
from junqi.models import gate_return
from junqi.models.flag_signal import draws
from junqi.search import gate_trade
from junqi.search.rescue import Defence
from scripts import fresh198
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.save_worlds import Prefix

N = 48
SEEDS = {"train": 4504198, "test": 4505198}

COUNTS = (3, 3, 3, 2, 2, 2, 2, 1, 1, 2, 3, 1)


def half(rng, fixed, right=False, split=9):
    stock = [r for r, n in enumerate(COUNTS, 1) for _ in range(n)]
    cells = [i for i in range(30, 60) if i not in CAMPS and i not in fixed]
    base = [0] * 60
    for i, r in fixed.items():
        stock.remove(r)
        base[i] = r
    while True:
        a = base.copy()
        available = cells.copy()
        for rank in reversed(stock):
            start = 55 if rank == 12 else 50 if rank == 11 else 35 if rank == 10 else 30
            i = rng.choice(
                [x for x in available if x >= start and (rank != 12 or x in (56, 58))]
            )
            a[i] = rank
            available.remove(i)
        if right:
            a = [a[mirror(i)] for i in range(60)]
        if bucket(a[30:]) == split:
            return a[30:]


def mirror(i):
    return i + 4 - 2 * (i % 5)


def board(rng, right=False, split=9):
    bottom = {30: 2, 32: 9, 35: 3, 40: 7, 41: 3, 45: 10, 50: 1, 51: 11, 56: 12}
    top = {25: 8, 26: 1, 27: 9}
    own = half(rng, bottom, right, split)
    rival = half(rng, {59 - i: r for i, r in top.items()}, right, split)
    return [-x for x in reversed(rival)] + own


def prefix(b, right, turn):
    actions = [(32, 27), (25, 30), (35, 36), (30, 40), (50, 46)]
    via = 30 if turn else 27
    actions += [(26, via), (34, 38), (via, 25)]
    g = Game(b, 0)
    h = []
    for i, j in actions:
        h.append(g.step((mirror(i), mirror(j)) if right else (i, j)))
    return h


def cases(split):
    rng = Random(SEEDS[split])
    for i in range(N):
        right = bool(i % 2)
        b = board(rng, right, 9 if split == "test" else i % 8)
        yield i, b, right


def checked(split):
    rows = list(cases(split))
    halves = {h for _, b, _ in rows for h in fresh198.fresh192.check.layout(b)}
    if len(halves) != 2 * N:
        raise ValueError("duplicate half")
    if split == "test":
        other = {
            h
            for _, _, b, _ in fresh198.openings()
            for h in fresh198.fresh192.check.layout(b)
        }
        if halves & other:
            raise ValueError("same opening as free play")
        fresh198.check(halves)
    return rows


def twins(b, right):
    roots = []
    for turn in (False, True):
        h = prefix(b, right, turn)
        v = reconstruct(private_setup(b, 0), 0, 0, h)
        known = Defence(v).guard.known
        if known[44 if right else 40] != {8} or known[29 if right else 25] != (
            {1} if turn else set(range(1, 8))
        ):
            raise ValueError("unexpected information")
        roots.append((h, v))
    a, z = [v for _, v in roots]
    if a.history == z.history or (a.board, a.actions, a.moved, a.quiet) != (
        z.board,
        z.actions,
        z.moved,
        z.quiet,
    ):
        raise ValueError("not a matched pair")
    return roots


def decision(b, h, v):
    args = private_setup(b, 0), 0, 0, h
    a, state = player().step(*args)
    p = gate_trade.Player(player(), selector=gate_return.identified)
    action, post = p.step(*args)
    if not p.trial and (a, state) != (action, post):
        raise ValueError("changed without a trial")
    if p.trial and (p.trial[:2] != (v, a) or p.trial[4] != state):
        raise ValueError("different root")
    # Even if no candidate is selected, verify a physical seat swap.
    armies = [b, *draws(v, 4, 19821)] if p.trial else [b]
    for army in armies:
        for alt in unchanged(v, army, 0, h):
            if not alt[1] and army is b:
                continue
            other = gate_trade.Player(player(), selector=gate_return.identified)
            m, z = other.step(*alt)
            if rotate(m, alt[1]) != action or z != post or other.trial != p.trial:
                raise ValueError("choice changed with hidden ranks or seat")
    return a, action


def play(b, h, action, intervene):
    # Evaluate the first free decision only. Plans after that move are honored.
    def at_root(actor, v, old):
        if len(v.history) == len(h):
            return gate_return.identified(actor, v, old)

    def make():
        left = gate_trade.Player(player(), selector=at_root) if intervene else player()
        return Prefix(left, h, 0), Prefix(player(), h, 1)

    line, y, p, w = games.verified(b, 0, make)
    k = len(h)
    if line[:k] != h or line[k][:3] != [0, *action]:
        raise ValueError("changed prefix or action")
    if intervene:
        trial = p[0].player.trial
        if not trial or w[0].player.trial != trial or (not y and len(line) <= k + 4):
            raise ValueError("unverified intervention")
    return {"tail": line[k:], "score": y}


def run(case):
    i, b, right = case
    (h0, v0), (h1, v1) = twins(b, right)
    quiet, a0 = decision(b, h0, v0)
    old, new = decision(b, h1, v1)
    if quiet != a0:
        raise ValueError("no confirmed engineer in the straight history")
    row = {"i": i, "straight": quiet, "turn": old, "chosen": new}
    if old != new:
        row["before"] = play(b, h1, old, False)
        row["after"] = play(b, h1, new, True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=SEEDS)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, checked(a.split))
