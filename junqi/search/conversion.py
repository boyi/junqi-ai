"""Convert a material advantage by testing whether a capture ends the game."""

from typing import NamedTuple

import torch

from junqi.agents.inference import Player, probabilities
from junqi.envs.game import BASES, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.search.balanced import assignments
from junqi.search.blockade import analyze
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.matched import starts
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import opening
from junqi.training.branches import finish


class Estimate(NamedTuple):
    move: tuple
    blocked: int
    failed: int
    old_score: float
    new_score: float


def candidates(v, old, *, screen=None, extended=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if extended and screen is None:
        raise ValueError("extended search requires a capture check")
    if v.board[old[1]] or sum(r < 0 for r in v.board) > (10 if extended else 7):
        return
    targets = [
        m
        for m in v.actions
        if v.board[m[1]] < 0 and v.moved[m[1]] and m[1] not in BASES
    ]
    if not targets:
        return
    ev = Evidence(v.history, stable_sampling=True)
    if not extended:
        low, high = mobility_bounds(ev)
        if low > 2 or mobile(v.board, 0) <= high:
            return
    g = Guard(v, ev)
    if g.danger or g.forced or terminal_moves(v, g)[0]:
        return
    allowed = choices(v, guard=g)
    if old not in allowed:
        return
    defence = Defence(v, g)
    moves = []
    for m in targets:
        if m not in allowed:
            continue
        outlook = analyze(v, m)
        if outlook.can_lose:
            continue
        # 091 only looks for an immediate win. 092 may also propose
        # delayed conversions, but only for certified captures.
        if not (outlook.can_win if screen is None else screen(v, m)):
            continue
        for k in (1, 2, 3):
            if defence.check([m], k, False):
                break
            if defence.check([old], k, True) and not defence.check([m], k, True):
                break
        else:
            moves.append(m)
    if moves:
        return ev, moves


def arms(search, v, ev, tag, count):
    raw = search.distribution(ev, v.history)
    rows = posterior(search, v, ev, raw).tolist()
    own = opening(v)
    for ranks in assignments(v, ev, rows, tag=tag, count=count):
        b = own.copy()
        for cell, rank in zip(ORIGINS, ranks, strict=True):
            b[cell] = -rank
        yield b


def evaluate(actor, v, old, moves, boards):
    sims = []
    counts = []
    for m in moves:
        pairs = list(starts(v, old, m, boards))
        new = pairs[1::2]
        blocked = sum(
            s.game.is_terminal() and s.game.get_rewards()[0] == 1 for s in new
        )
        failed = sum(s.prefix[0][3] == 2 for s in new)
        counts.append((blocked, failed))
        sims.extend(pairs)
    rewards = finish(actor, sims)
    n = len(boards)
    for k, m in enumerate(moves):
        values = rewards[2 * n * k : 2 * n * (k + 1)]
        yield Estimate(m, *counts[k], sum(values[::2]) / n, sum(values[1::2]) / n)


@torch.no_grad()
def forecasts(actor, v, old, *, screen=None):
    possible = candidates(v, old, screen=screen)
    if possible is None:
        return []
    ev, moves = possible
    try:
        boards = [
            list(arms(actor.search, v, ev, tag, 16))
            for tag in ("convert", "convert-check")
        ]
    except ArithmeticError:
        return []
    rows = [evaluate(actor, v, old, moves, group) for group in boards]
    return list(zip(*rows, strict=True))


def pick(old, reports, strict=False, *, cautious=False):
    """Insist on high immediate conversion and no quick-score regression in either batch."""
    options = []
    for a, b in reports:
        if a.move != b.move:
            raise ValueError("mismatched batches")
        if (
            min(a.blocked, b.blocked) < 15
            or a.new_score < a.old_score
            or b.new_score < b.old_score
        ):
            continue
        if cautious and (a.failed or b.failed):
            continue
        if strict and a.new_score == a.old_score and b.new_score == b.old_score:
            continue
        options.append(
            (
                -(a.blocked + b.blocked),
                a.failed + b.failed,
                -a.new_score - b.new_score,
                a.move,
            )
        )
    return min(options)[-1] if options else old


def refine(actor, v, base, strict=False, *, cautious=False):
    old = v.actions[base.index(max(base))]
    new = pick(old, forecasts(actor, v, old), strict, cautious=cautious)
    if new == old:
        return base
    return [float(a == new) for a in v.actions]


class ConversionPlayer(Player):
    """Offline 091 using a frozen 061 actor. Same private API as Player."""

    def __init__(self, path, *, cautious=False):
        super().__init__(path)
        self.cautious = cautious

    def distribution(self, own, side, first, events):
        v = reconstruct(own, side, first, events)
        scores = refine(
            self.actor, v, probabilities(self.actor, v), cautious=self.cautious
        )
        return dict(zip((rotate(m, side) for m in v.actions), scores, strict=True))
