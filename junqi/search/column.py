"""Private-view defence against an officer advancing on the exposed flag."""

from dataclasses import dataclass, field

import torch

from junqi._engine import column_race
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.search import pursuit
from junqi.search.advance140 import State
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.partition_cover import pick
from junqi.search.rescue import Defence
from junqi.search.sampling import opening, supported

LOSS_FUEL = 85000
SAVE_FUEL = 16000


@dataclass(frozen=True)
class Threat:
    source: int
    rank: int
    mine: bool


@dataclass(frozen=True)
class Choice:
    threat: Threat
    depth: int
    moves: tuple[Action, ...]


def target(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal control")
    i, j = old
    if (
        not v.history
        or 9 in v.board
        or v.quiet >= 60
        or mobile(v.board, 0) < 4
        or v.board[i] < 4
        or v.board[j]
        or len(v.actions) < 2
    ):
        return
    away, _, x, y, *_ = v.history[-1]
    if away != 1 or x < 25 or x in BASES or y not in (0, 1) or v.board[x] != -13:
        return
    # The proposed piece must be the last one able to remove this rank.
    other = max(
        (
            v.board[k]
            for k in range(60)
            if k != i and k not in BASES and 1 <= v.board[k] <= 10
        ),
        default=0,
    )
    if other >= v.board[i]:
        return
    ranks = supported(Evidence(v.history))
    if min(ranks[x]) < 4 or max(ranks[x]) > 9:
        return
    r = max((r for r in ranks[x] if other < r <= v.board[i]), default=0)
    if not r:
        return
    f = v.board.index(12)
    mine = v.board[f - 5] == 11 and all(v.board[u] in (10, 11) for u in (f - 1, f + 1))
    if mine and not any(1 in ids and k not in BASES for k, ids in ranks.items()):
        return
    return Threat(x, r, mine)


def race(d, q, moves, depth, hold, fuel=None):
    v = d.v
    check(v)
    b = list(v.board)
    if q.mine:
        gate = b.index(12) - 5
        if b[gate] != 11:
            raise ValueError("missing entrance mine")
        b[gate] = 0
    masks = d.masks.copy()
    if hold:
        masks[q.source] &= (2 << q.rank) - 1
    else:
        masks[q.source] = 1 << q.rank
    if not masks[q.source] or not d.masks[q.source] & (1 << q.rank):
        raise ValueError("unsupported attacker")
    if fuel is None:
        fuel = SAVE_FUEL if hold else LOSS_FUEL
    flags = column_race(b, masks, v.quiet, moves, q.source, depth, hold, fuel)
    return tuple(m for m, ok in zip(moves, flags, strict=True) if ok)


def inspect(v, old):
    q = target(v, old)
    if q is None:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes:
        return
    depth = next((k for k in (5, 4, 3) if race(d, q, [old], k, False)), 0)
    if not depth:
        return
    pool = [m for m in v.actions if not v.board[m[1]] and m != old and m in g.allowed]
    held = race(d, q, pool, depth, True)
    if held:
        legal = pursuit.screen(v, old, held)
        return Choice(q, depth, tuple(m for m in held if m in legal))
    return Choice(q, depth, ())


RULES = ("exposed", "cross", "wide")


def accepts(q, old, rule):
    if rule not in RULES:
        raise ValueError("invalid column rule")
    return not q.mine or rule == "wide" or (rule == "cross" and old[0] >= 30 > old[1])


@dataclass(frozen=True)
class Plan:
    root: View
    move: Action
    threat: Threat
    remaining: int

    def advance(self, v):
        if (
            len(v.history) != len(self.root.history) + 2
            or v.history[:-2] != self.root.history
            or v.history[-2][:3] != (0, *self.move)
            or v.history[-1][0] != 1
            or opening(v) != opening(self.root)
        ):
            raise ValueError("stale column plan")
        _, src, dst, outcome, *_ = v.history[-1]
        q = self.threat
        if (
            src != q.source
            or outcome not in (0, 1)
            or dst in BASES
            or self.move[1] == q.source
            and v.history[-2][3] != 2
        ):
            return
        ranks = supported(Evidence(v.history))[dst]
        live = [r for r in ranks if r <= q.rank]
        if not live or (q.mine and v.board[v.board.index(12) - 5] != 11):
            return
        return Threat(dst, max(live), q.mine)


@dataclass(frozen=True)
class Pending:
    base: State = field(default_factory=State)
    used: bool = False
    plan: Plan | None = None


def continue_race(actor, v, old, plan):
    q = plan.advance(v)
    if not q:
        return old, None
    d = Defence(v)
    depth = plan.remaining
    chosen = old
    if not race(d, q, [old], depth, True, LOSS_FUEL):
        # Re-check with the actual legal set. Never rely on the hypothetical
        # absence of a mine to make a move or to cancel a mandatory defence.
        g = d.guard
        if g.forced or g.danger or g.probes:
            return old, None
        pool = [m for m in v.actions if m != old and m in g.allowed]
        safe = race(d, q, pool, depth, True, LOSS_FUEL)
        if not safe:
            return old, None
        allowed = pursuit.screen(v, old, safe)
        if not allowed:
            return old, None
        chosen = pick(actor, v, allowed)
    return chosen, Plan(v, chosen, q, depth - 1) if depth > 1 else None


class Player:
    def __init__(self, base, rule="cross", *, follow=True):
        if rule not in RULES:
            raise ValueError("invalid column rule")
        self.base, self.actor = base, base.actor
        self.rule, self.follow = rule, follow

    def decide(self, v, old, choice):
        m = pick(self.actor, v, choice.moves)
        plan = Plan(v, m, choice.threat, choice.depth - 1) if self.follow else None
        return m, plan

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        state = state or Pending()
        raw, post = self.base.step(own, seat, first, h, state.base)
        if (state.used and not state.plan) or state.base != State() or post != State():
            return raw, Pending(post, state.used)
        old = rotate(raw, seat)
        v = reconstruct(own, seat, first, h)
        if state.plan:
            move, plan = continue_race(self.actor, v, old, state.plan)
            return rotate(move, seat), Pending(post, True, plan)
        if (a := inspect(v, old)) and a.moves and accepts(a.threat, old, self.rule):
            m, plan = self.decide(v, old, a)
            return rotate(m, seat), Pending(post, True, plan)
        return raw, Pending(post)
