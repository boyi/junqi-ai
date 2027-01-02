"""Cover an open flag approach or shelter a second attacker before trading."""

from dataclasses import dataclass

import torch

from junqi._engine import coverage_status, moves
from junqi.envs.game import BASES, CAMPS, reconstruct, rotate
from junqi.search import bomb_cover204 as four
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after
from junqi.search.opening_vote import mirror
from junqi.search.paired_reply import check
from junqi.search.rail_escape import free
from junqi.search.reflection import action
from junqi.search.rescue import Defence
from junqi.search.sampling import match, opening
from junqi.search.tree import Simulation


def vacant(v):
    """The defence needs a reserve and the attack needs someone to stay."""
    check(v)
    pieces = {i for i, _ in v.actions}
    return len(pieces) >= 2 and all(i < 30 for i in pieces)


def returning(v):
    return [
        (i, j)
        for i, j in v.actions
        if i < 30 <= j and j not in BASES and not v.board[j]
    ]


def screening(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference")
    if not v.history or v.history[-1][0] != 1 or len(v.actions) < 2:
        return False
    units = {i for i, _ in v.actions}
    if v.board[old[1]]:
        return (
            len(units) == 2
            and v.board[old[1]] == -13
            and any(i != old[0] and j in CAMPS and not v.board[j] for i, j in v.actions)
        )
    _, _, x, status, *_ = v.history[-1]
    return (
        len(units) <= 3
        and old[1] < 30
        and v.quiet < 62
        and status in (0, 1)
        and v.board[x] == -13
        and not v.board[v.board.index(12) - 5]
        and bool(returning(v))
    )


def open_route(board, x, gate):
    """Is the gate within two ordinary moves through vacant squares?"""
    b = list(board)
    b[x] = -2
    options = [j for i, j in moves(b, 1) if i == x and not b[j]]
    return gate in options or any(
        (j, gate) in moves(after(b, x, j), 1) for j in options
    )


def gap(d, old, *, budget=12500):
    """A public staging reply with no common three-turn defence in the model.

    Failure here is a risk signal, not a forced-loss proof. Other enemy
    masks are still supersets. A cutoff is evidence in neither direction.
    """
    v = d.v
    target = v.history[-1][2]
    gate = v.board.index(12) - 5
    for event, b, ranks, clock in four.responses(d, old):
        i, j, outcome = event
        if i != target or outcome or j == gate or not open_route(b, j, gate):
            continue
        if all(
            coverage_status(b, ranks, clock, m, 3, budget) is False for m in moves(b, 0)
        ):
            return event


def redeploy(d, old, state):
    v = d.v
    if coverage_status(v.board, d.masks, v.quiet, old, 3, 65000) is not True:
        return
    if gap(d, old) is None:
        return
    pool = [m for m in returning(v) if m in d.guard.allowed and m not in d.guard.hangs]
    for m in sorted(pool, key=lambda a: (a[1] // 5, a)):
        if coverage_status(v.board, d.masks, v.quiet, m, 3, 65000) is not True:
            continue
        answers = four.cover(d, m)
        if answers:
            return four.Plan(state, v, m, answers)


def compatible(v, evidence, fixed):
    """Construct one complete assignment from the public constraints alone."""
    options = {k: sorted(rs) for k, rs in evidence.options.items()}
    for i, r in fixed.items():
        t = evidence.at[i]
        if r not in options[t]:
            return
        options[t] = [r]
    try:
        army = match(options, sorted(options, key=lambda t: len(options[t])))
    except ValueError:
        return
    b = opening(v)
    for i, r in army.items():
        b[i] = -r
    return b


def collapse(d, old, other):
    """One feasible trade followed by the loss of our last legal move."""
    v = d.v
    i, j = old
    if coverage_status(v.board, d.masks, v.quiet, old, 1, 12000) is not False:
        return
    e = Evidence(v.history)
    b = d.guard.possible.copy()
    b[i] = b[j] = 0
    for x, y in moves(b, 1):
        if y != other:
            continue
        for r in sorted(d.guard.known[j]):
            if combat(v.board[i], r) != 3:
                continue
            for s in sorted(d.guard.known[x]):
                if s > 10 or combat(s, v.board[y]) not in (1, 3):
                    continue
                a = compatible(v, e, {j: r, x: s})
                if a is None:
                    continue
                sim = Simulation(a, v.history)
                if sim.decision() != v:
                    raise ValueError("different public prefix")
                sim.move(old)
                reply = rotate((x, y), 1)
                if sim.game.is_terminal() or reply not in sim.decision().actions:
                    continue
                sim.move(reply)
                if sim.game.is_terminal() and sim.game.get_rewards()[0] < 0:
                    return x, y, r, s


def shelter(d, old):
    v = d.v
    i, j = old
    outcomes = {combat(v.board[i], r) for r in d.guard.known[j]}
    if 3 not in outcomes or not outcomes <= {1, 3}:
        return
    (other,) = {a for a, _ in v.actions} - {i}
    if not any(combat(v.board[other], r) in (1, 3) for r in d.guard.known[j]):
        return
    for m in sorted(v.actions):
        a, z = m
        if a != other or z not in CAMPS or v.board[z] or m not in d.guard.allowed:
            continue
        contacts = moves(after(list(v.board), a, z), 0)
        if old not in contacts or (z, j) not in contacts:
            continue
        if coverage_status(v.board, d.masks, v.quiet, m, 2, 16000) is not True:
            continue
        if collapse(d, old, other):
            return m
        return


def choose(v, old, state):
    if not screening(v, old):
        return
    # The engine visits moves in square order. Run the bounded search in
    # one orientation; reflect every public answer back, not only the root.
    if v.board.index(12) % 5 < 2:
        result = choose(mirror(v), action(old), state)
        if isinstance(result, four.Plan):
            answers = {
                (*action((i, j)), status): action(a)
                for (i, j, status), a in result.answers.items()
            }
            return four.Plan(state, v, action(result.move), answers)
        return action(result) if result else None
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes:
        return
    if v.board[old[1]]:
        return shelter(d, old)
    return redeploy(d, old, state)


@dataclass(frozen=True)
class Checkpoint:
    remaining: four.Cover


class Player:
    """Compare one redeployment, fixed defence and a protected counterattack."""

    def __init__(self, base, mode="vacant"):
        if mode not in ("once", "hold", "pair", "vacant"):
            raise ValueError("unknown continuation")
        self.base = base
        self.actor = base.actor
        self.mode = mode
        self.protect = mode in ("pair", "vacant")

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        args = own, seat, first, h
        if isinstance(pending, four.Plan):
            a, post = four.Player(self.base).step(*args, pending)
            return a, Checkpoint(post) if self.protect else post

        guard = pending.remaining if isinstance(pending, Checkpoint) else None
        state = guard.base if guard else pending
        if guard:
            guard.validate(reconstruct(*args))
        a, post = self.base.step(*args, state)
        old = rotate(a, seat)
        if free(state) and isinstance(post, State) and free(post):
            v = reconstruct(*args)
            if v.board[old[1]]:
                consider = self.protect
            else:
                consider = guard is None and (self.mode != "vacant" or vacant(v))
            if consider:
                choice = choose(v, old, post)
                if isinstance(choice, four.Plan):
                    next_state = post if self.mode == "once" else choice
                    return rotate(choice.move, seat), next_state
                if choice:
                    return rotate(choice, seat), four.Cover(post, v, choice, 1)
        if guard:
            # Leave 191 to honor the remaining two turns of the certificate.
            return self.base.step(*args, guard)
        return a, post
