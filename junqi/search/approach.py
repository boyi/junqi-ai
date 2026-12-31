"""112. Avoid a conditional four-turn loss with a common, executable defence."""

from dataclasses import dataclass
from math import fsum

import torch

from junqi._engine import approach_losses, extended_defence
from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.models.policy import load_actor
from junqi.search import flank, intruder, last_guard, tempo
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices

LOSS_FUEL = 12000
HOLD_FUEL = 1_000_000


@dataclass(frozen=True)
class Cover:
    previous: View
    move: Action
    masks: tuple[int, ...]
    remaining: int
    deferred: Action | None = None


@dataclass(frozen=True)
class Decision:
    move: Action
    pending: Cover | flank.Pledge | tempo.Pending | None = None
    threat: tuple[int, ...] = ()
    mass: float = 0.0


def eligible(v, move):
    if (
        not v.history
        or v.board[move[1]]
        or v.quiet > 62
        or 9 in v.board
        or len(v.actions) < 2
    ):
        return False
    p, _, j, result, *_ = v.history[-1]
    return (
        p == 1
        and j >= 25
        and j not in BASES
        and result in (0, 1)
        and v.board[j] == -13
        and sum(x < 0 for x in v.board) <= 10
        and sum(i not in BASES and 1 <= r <= 10 for i, r in enumerate(v.board)) <= 2
    )


def risk(v, d, old):
    """One joint losing line for a class of possible attackers. Other cells
    keep their full public support. Never access a particular hidden army.
    """
    j = v.history[-1][2]
    top = max(
        (r for i, r in enumerate(v.board) if i not in BASES and 1 <= r <= 9), default=0
    )
    ranks = tuple(sorted(r for r in d.guard.known[j] if top < r <= 9))
    if not ranks:
        return ()
    masks = d.masks.copy()
    masks[j] = sum(1 << r for r in ranks)
    if approach_losses(v.board, masks, v.quiet, [old], 4, LOSS_FUEL)[0]:
        return ranks
    return ()


def held(v, masks, move, depth):
    # A flag revealed since an earlier proof may still be ambiguous in
    # its deliberately wider masks. Keep the older proof reproducible.
    board = tuple(
        -13 if r == -12 and masks[i] != 1 << 12 else r for i, r in enumerate(v.board)
    )
    return extended_defence(board, masks, v.quiet, move, depth, True, HOLD_FUEL)


def project(plan, v):
    """Replay both public outcomes with the same abstraction as Position::cover.

    This leaves the original witness within its original fuel budget. Do not
    narrow other tokens, infer a turn on a rail, or infer a flag from a death.
    """
    masks = list(plan.masks)
    for away, i, j, result, own, *_ in v.history[-2:]:
        if not away and not result:
            continue
        cell = i if away else j
        previous = masks[cell]
        masks[cell] = 0
        if not result:
            masks[j] = previous & ((1 << 11) - 2)
        elif (away and result == 1) or (not away and result == 2):
            masks[j] = sum(
                1 << r
                for r in range(1, 11 if away else 13)
                if previous & (1 << r)
                and (combat(r, own) if away else combat(own, r)) == result
            )
    return tuple(masks)


@torch.no_grad()
def supported(actor, v, old, move, d):
    # Never ask an approximate value predictor to veto a public forced loss.
    if approach_losses(v.board, d.masks, v.quiet, [old], 4, LOSS_FUEL)[0]:
        return True
    ev = Evidence(v.history, stable_sampling=True)
    prior = actor.search.distribution(ev, v.history)
    rows = posterior(actor.search, v, ev, prior).tolist()
    return all(
        tempo.compare(actor, v, ev, rows, [old, move], seed).prefers_return
        for seed in tempo.SEEDS
    )


def rescue(actor, v, old, *, balanced=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    same = Decision(old)
    if not eligible(v, old):
        return same
    d = Defence(v)
    if d.guard.forced or d.guard.danger:
        return same
    danger = risk(v, d, old)
    if not danger:
        return same
    j = v.history[-1][2]
    ev = Evidence(v.history)
    weights = actor.search.distribution(ev, v.history)[ORIGINS.index(ev.at[j])].tolist()
    total = fsum(weights[r - 1] for r in d.guard.known[j])
    mass = fsum(weights[r - 1] for r in danger) / total if total else 0.0
    if mass < intruder.MIN_GAIN:
        return same
    pool = choices(v, guard=d.guard) - d.guard.hangs - {old}
    prior = neural_prior(actor, v)
    for a in sorted(pool, key=lambda m: (-prior[v.actions.index(m)], m)):
        if held(v, d.masks, a, 4):
            if balanced and not supported(actor, v, old, a, d):
                return same
            cover = Cover(v, a, tuple(d.masks), 3, old if balanced else None)
            return Decision(a, cover, danger, mass)
    return same


def resume(actor, v, old, plan):
    check(v)
    d = Defence(v)
    prior = d.past(1)
    if (
        old not in v.actions
        or plan.remaining not in (1, 2, 3)
        or prior is None
        or prior[0].v != plan.previous
        or prior[1] != plan.move
    ):
        raise ValueError("stale approach cover")
    k = plan.remaining
    masks = project(plan, v)
    if held(v, masks, old, k):
        move = old
    else:
        pool = {m for m in v.actions if held(v, masks, m, k)}
        if not pool:
            raise ArithmeticError("missing four-turn defence")
        safe = pool & choices(v, guard=d.guard)
        move = intruder.select(actor, v, safe - d.guard.hangs or safe or pool)
    # Only the immediately following turn can restore an interrupted
    # attack. Keep the original proof as well as the extended horizon.
    retry = plan.deferred
    if (
        k == 3
        and retry is not None
        and retry != move
        and retry in plan.previous.actions
        and not plan.previous.board[retry[1]]
        and retry in v.actions
        and not v.board[retry[1]]
        and retry not in d.guard.hangs
        and retry in choices(v, guard=d.guard)
        and held(v, masks, retry, k)
        and not held(v, d.masks, move, 4)
        and held(v, d.masks, retry, 4)
    ):
        move = retry
    return Decision(move, Cover(v, move, masks, k - 1) if k > 1 else None)


def decide(actor, v, old, pending=None, *, balanced=False):
    if isinstance(pending, Cover):
        return resume(actor, v, old, pending)
    q = last_guard.decide(actor, v, old, pending, renew=True)
    if pending or q.pending:
        return Decision(q.move, q.pending)
    return rescue(actor, v, q.move, balanced=balanced)


class ApproachPlayer:
    """Keep one private cover per side, cleared at the start of each match."""

    def __init__(self, path, *, balanced=False):
        self.balanced = balanced
        self.actor = load_actor(path)

    def step(self, own, side, first, events, pending=None):
        v = reconstruct(own, side, first, events)
        p = probabilities(self.actor, v)
        q = decide(
            self.actor, v, v.actions[p.index(max(p))], pending, balanced=self.balanced
        )
        return rotate(q.move, side), q.pending
