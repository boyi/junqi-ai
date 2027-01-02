"""Defend a four-turn rush before sending a bomb away from home."""

from dataclasses import dataclass

import torch

from junqi._engine import coverage_status, extended_defence, moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.search import intercept
from junqi.search.advance140 import Promise, State
from junqi.search.evidence import combat, turns
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rail_escape import free
from junqi.search.relay_guard import Cover
from junqi.search.rescue import Defence


def screening(v, old):
    """Cheap trigger, independent of what the attackers really are."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    i, j = old
    return (
        v.board[i] == 10
        and not v.board[j]
        and j // 5 <= i // 5
        and v.quiet < 62
        and bool(v.history)
        and v.history[-1][0] == v.history[-1][3] == 1
    )


def danger(v, old):
    if not screening(v, old):
        return
    d = Defence(v)
    g = d.guard
    x = v.history[-1][2]
    if g.danger or g.forced or g.probes or min(g.known[x]) < 7:
        return
    if extended_defence(v.board, d.masks, v.quiet, old, 4, False, 250000):
        return d


def responses(d, m):
    """For a quiet move, group every possible attack by its public result.

    Identity constraints on other cells are NOT tightened after contact.
    The resulting supersets can reject an adequate defence, never justify one
    by removing a real attacker.
    """
    v = d.v
    if m not in v.actions or v.board[m[1]]:
        raise ValueError("expected a quiet move")
    board = after(list(v.board), *m)
    occupied = {i for i, r in enumerate(board) if r}
    reach = after(d.guard.possible, *m)
    for x, y in moves(reach, 1):
        by_outcome = {}
        detour = turns(x, y, occupied)
        for r in d.guard.known[x]:
            if r > 10 or (detour and r != 1):
                continue
            status = combat(r, board[y]) if board[y] else 0
            by_outcome[status] = by_outcome.get(status, 0) | (1 << r)
        for status, mask in by_outcome.items():
            b = board.copy()
            ranks = d.masks.copy()
            ranks[x] = b[x] = 0
            if status in (0, 1):
                b[y] = -13
                ranks[y] = mask
            elif status == 3:
                b[y] = 0
            yield (x, y, status), b, ranks, 0 if status else v.quiet + 2


def cover(d, m, *, budget=12500):
    """Spend separately per response. Every observed branch needs a witness."""
    answers = {}
    for key, board, masks, clock in responses(d, m):
        if key[2] == 4:
            return
        legal = sorted(moves(board, 0), key=lambda a: (a[1] != key[1], a[1] < 45, a[1]))
        for a in legal:
            if coverage_status(board, masks, clock, a, 3, budget) is True:
                answers[key] = a
                break
        else:
            return
    return answers


@dataclass(frozen=True)
class Plan:
    base: State
    root: View
    move: Action
    answers: dict

    def response(self, v):
        check(v)
        Promise(self.root, self.move).depth(v)
        m = self.answers.get(v.history[-1][1:4])
        if m is None or m not in v.actions:
            raise ValueError("uncovered reply")
        return m


def defend(actor, d, old, post):
    v = d.v
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    pool = [
        (i, j)
        for i, j in v.actions
        if j >= 30
        and j not in BASES
        and not v.board[j]
        and (i != old[0] or j // 5 > i // 5)
        and (i, j) != old
    ]
    # First try to bring the same bomb back. A hanging blocker is acceptable
    # only if it also passes the full four-turn check.
    pool.sort(key=lambda a: (a[0] != old[0], -prior[a]))
    for m in pool:
        if coverage_status(v.board, d.masks, v.quiet, m, 3, 65000) is not True:
            continue
        answers = cover(d, m)
        if answers:
            return Plan(post, v, m, answers)


class Player:
    """Run above 191. All commitments live in the state of this game."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        plan = pending if isinstance(pending, Plan) else None
        state = plan.base if plan else pending
        a, post = self.base.step(own, seat, first, h, state)
        if not plan and (
            not free(state) or not isinstance(post, State) or not free(post)
        ):
            return a, post
        v = reconstruct(own, seat, first, h)
        old = rotate(a, seat)
        if plan:
            fallback = plan.response(v)
            chosen = old if intercept.holds(Defence(v), [old], 3) else fallback
            flags = post if isinstance(post, State) else state
            clean = State(warned=flags.warned, early=flags.early)
            return rotate(chosen, seat), Cover(clean, v, chosen, 2)
        d = danger(v, old)
        if d is not None:
            new = defend(self.actor, d, old, post)
            if new is not None:
                return rotate(new.move, seat), new
        return a, post
