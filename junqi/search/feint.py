"""Reposition a small probing officer while keeping the same targets in reach."""

from typing import NamedTuple

import torch

from junqi._engine import moves
from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, CAMPS, reconstruct, rotate
from junqi.models import feint, feint_net
from junqi.models.policy import load_actor
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices

MODES = ("joint", "plain", "signal")


class Change(NamedTuple):
    move: tuple[int, int]
    before: tuple[float, ...]
    after: tuple[float, ...]


def candidate(v, m):
    return (
        v.quiet < 48
        and -12 not in v.board
        and 2 <= v.board[m[0]] <= 5
        and feint.eligible(v, m)
    )


def targets(v, m):
    b = after(list(v.board), *m)
    return {j for i, j in moves(b, 0) if i == m[1] and b[j] < 0}


def options(v, old):
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return []
    wanted = targets(v, old)
    if not wanted or not wanted.isdisjoint(BASES):
        return []
    # Do not undo this token's last move or turn a probe into a retreat.
    last = (
        v.history[-2][1] if len(v.history) >= 2 and v.history[-2][2] == old[0] else -1
    )
    safe = choices(v, guard=g) - g.hangs - g.waste - g.losses
    if old not in safe:
        return []
    opts = [
        m
        for m in sorted(safe)
        if m[0] == old[0]
        and not v.board[m[1]]
        and m[1] not in BASES
        and m != old
        and m[1] != last
        and m[1] // 5 <= old[1] // 5 + 1
        and wanted <= targets(v, m)
    ]
    return sorted(d.check(opts, 3, True)) if opts else []


def select(mode, moves, estimates):
    """Only the joint model has interpretable first two outputs."""
    before = estimates[0]
    choices = []
    for m, z in zip(moves[1:], estimates[1:], strict=True):
        if mode == "signal":
            if (
                m[1] in CAMPS
                or sum(z[:2]) < sum(before[:2]) + 0.10
                or z[2] > before[2] - 0.10
                or z[3] > before[3] - 0.05
            ):
                continue
        elif z[3] > before[3] - 0.25:
            continue
        choices.append((z[3], z[2], m, z))
    if choices:
        _, _, m, z = min(choices)
        return Change(m, tuple(before), tuple(z))


def consider(actor, nets, v, old, modes=MODES):
    check(v)
    if old not in v.actions or not set(modes) <= set(MODES):
        raise ValueError("invalid move or mode")
    if not candidate(v, old):
        return {}
    x = feint.encode(actor.search, v, old)
    if x is None:
        return {}
    cache = {}
    for mode in modes:
        name = "plain" if mode == "plain" else "joint"
        if name not in cache:
            cache[name] = (
                feint_net.predict(nets[name], torch.tensor([x], dtype=torch.float32))
                .mean(0)[0]
                .tolist()
            )
    active = [
        k
        for k in modes
        if (
            cache["joint"][2] >= 0.45 and v.board[old[0]] <= 4
            if k == "signal"
            else cache[k][3] >= 0.62
        )
    ]
    if not active:
        return {}
    moves = [old]
    features = []
    for m in options(v, old):
        if m[1] in CAMPS:
            moves.append(m)
        elif (z := feint.encode(actor.search, v, m)) is not None:
            moves.append(m)
            features.append(z)
    if len(moves) == 1:
        return {}
    out = {}
    for mode in active:
        name = "plain" if mode == "plain" else "joint"
        scores = []
        if features:
            scores = (
                feint_net.predict(
                    nets[name], torch.tensor(features, dtype=torch.float32)
                )
                .mean(0)
                .tolist()
            )
        it = iter(scores)
        estimates = [cache[name]] + [
            [0.0] * 4 if m[1] in CAMPS else next(it) for m in moves[1:]
        ]
        pick = select(mode, moves, estimates)
        if pick:
            out[mode] = pick
    return out


def decide(actor, nets, v, used, mode):
    if mode not in MODES:
        raise ValueError("invalid mode")
    check(v)
    p = probabilities(actor, v)
    old = v.actions[p.index(max(p))]
    pick = None if used else consider(actor, nets, v, old, [mode]).get(mode)
    return old, pick


class FeintPlayer:
    def __init__(self, base, weights, mode="joint"):
        self.actor = load_actor(base)
        self.nets = feint_net.load(weights)
        self.mode = mode

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        old, pick = decide(self.actor, self.nets, v, used, self.mode)
        return rotate(pick.move if pick else old, side), used or bool(pick)
