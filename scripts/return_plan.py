"""A public-prefix probe for two pieces giving back consecutive quiet moves."""

from dataclasses import dataclass

import torch
from junqi._engine import moves

from junqi.envs.game import Action, reconstruct, rotate
from junqi.models.choice_belief import distribution
from junqi.models.engagement import posterior
from junqi.search.evidence import Evidence
from junqi.search.matched import complete, starts
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler
from scripts import regroup_search as search
from scripts.assault_search import safe_replacement
from scripts.check_draws import choose
from scripts.world_order import reordered

DRAWS = 8
SEED = 12901
MODES = ("early", "late", "forecast", "intent")


def independent(v, old):
    """Detect the first possible change without reading any future events."""
    if len(v.history) < 4 or v.quiet < 4 or v.board[old[1]] or old not in v.actions:
        return False
    a, u, b, _ = v.history[-4:]
    return old == a[1:3][::-1] and len(set(a[1:3] + u[1:3] + b[1:3])) == 6


def closing(v):
    """The other piece has already returned. The current move would close the cycle."""
    if v.quiet < 6 or len(v.history) < 6:
        return False
    a, _, b, _, c, _ = v.history[-6:]
    return c[1:3] == a[1:3][::-1] and len(set(a[1:3] + b[1:3])) == 4


def routes(board, own_move, reply):
    """Which types can make the observed quiet reply? Keep every blocker."""
    a, b = own_move
    i, j = reply
    mask = [11 if p else 0 for p in board]
    mask[a], mask[b] = 0, 11
    result = []
    for rank in (1, 2):  # engineer, any other movable piece
        mask[i] = rank
        result.append((i, j) in moves(mask, 0))
    return tuple(result)


def transpose(v, own, side, first, h):
    a, u, b, _ = v.history[-4:]
    board = reconstruct(own, side, first, h[:-4]).board
    before = routes(board, a[1:3], u[1:3])
    if not any(before) or before != routes(board, b[1:3], u[1:3]):
        return None
    return reordered(v, own, side, first, h)


def yields(v, old):
    """Is there a higher officer who could occupy the vacated square?"""
    i, j = old
    board = list(v.board)
    board[j], board[i] = board[i], 0
    return any(z == i and board[j] < board[x] <= 9 for x, z in moves(board, 0))


def armies(base, v, *, seed=SEED):
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    net = base.actor.search
    rows = posterior(net, v, ev, net.distribution(ev, v.history))
    layout = distribution(base.nets, v.history)
    return complete(
        v, Sampler(ev, rows.tolist()), layout.tolist(), seed=seed, count=DRAWS
    )


def follow(player, own, side, first, events, post, move, reply):
    """Take only the public events out of a simulation. Resume the real private plan."""
    from junqi.challenge119 import reverse

    suffix = [move, reply]
    if side:
        suffix = [reverse(e) for e in suffix]
    action, _ = player.step(own, side, first, [*events, *suffix], post)
    return rotate(action, side)


def predict(base, player, v, old, new, own, side, first, events, post, *, seed=SEED):
    try:
        boards = armies(base, v, seed=seed)
    except (ValueError, ArithmeticError):
        return None
    a, _, b, _ = v.history[-4:]
    undo = {a[1:3][::-1]: b[1:3][::-1], b[1:3][::-1]: a[1:3][::-1]}
    # Publicly indistinguishable simulated continuations share a decision.
    cache = {}
    totals = [0, 0, 0]  # quiet cycles by branch, officer follow-ups on the original
    for k, sim in enumerate(starts(v, old, new, boards)):
        branch = k % 2
        m = (old, new)[branch]
        if sim.game.is_terminal():
            return None
        opp = sim.decision()
        check(opp)
        sim.move(choose(base.actor, opp))
        if sim.game.is_terminal():
            return None
        u = sim.decision()
        check(u)
        if m not in undo:
            continue
        if u not in cache:
            cache[u] = follow(player, own, side, first, events, post, *sim.prefix)
            if cache[u] not in u.actions:
                raise ValueError("incompatible private continuation")
        x, y = cache[u]
        totals[branch] += int(u.quiet >= 6 and not u.board[y] and cache[u] == undo[m])
        if branch == 0 and y == old[0] and v.board[old[0]] < u.board[x] <= 9:
            totals[2] += 1
    return tuple(totals)


@dataclass(frozen=True)
class Offer:
    ply: int
    old: Action
    new: Action
    late: bool
    clears: bool
    counts: tuple[int, int, int] | None

    def accept(self, mode):
        if mode == "late":
            return self.late
        if mode == "early":
            return not self.late
        if mode not in ("forecast", "intent"):
            raise ValueError("unknown return strategy")
        if self.late or self.counts is None:
            return False
        old, new, followups = self.counts
        if followups or (mode == "forecast" and self.clears):
            return False
        return 2 * old >= DRAWS and old > new


def blocked(state, t):
    if isinstance(state, search.State):
        return (
            not state.used
            or state.base.inner is not None
            or (state.base.until is not None and state.base.until > t)
        )
    return state is not None


class Trial:
    """Single-game controller around 119 or the 128 regression player."""

    def __init__(self, base, mode="forecast", head=None):
        if mode not in MODES:
            raise ValueError("unknown return strategy")
        self.mode, self.base, self.head = mode, base, head
        self.actor = base.actor
        self.player = self.fresh()
        self.offer = None

    def fresh(self):
        if self.head is None:
            return self.base
        return search.Trial(self.base, self.head, mode="learned")

    @torch.no_grad()
    def step(self, own, side, first, events, state=None):
        move, post = self.player.step(own, side, first, events, state)
        t = len(events)
        if self.offer is not None or t < 4 or blocked(state, t) or blocked(post, t):
            return move, post
        old = rotate(move, side)
        v = reconstruct(own, side, first, events)
        if not independent(v, old) or closing(v) != (self.mode == "late"):
            return move, post
        alt = transpose(v, own, side, first, events)
        if not alt:
            return move, post
        action, plan = self.fresh().step(own, side, first, alt, state)
        new = rotate(action, side)
        if (
            plan != post
            or old == new
            or new not in v.actions
            or v.board[new[1]]
            or not safe_replacement(v, old, new, Defence(v))
        ):
            return move, post
        clears = yields(v, old)
        counts = None
        if self.mode == "intent" or (self.mode == "forecast" and not clears):
            core = self.base if self.head is None else self.base.base
            counts = predict(
                core, self.fresh(), v, old, new, own, side, first, events, post
            )
        self.offer = Offer(t + 1, old, new, closing(v), clears, counts)
        return (action if self.offer.accept(self.mode) else move), post
