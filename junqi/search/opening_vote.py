"""One opening decision when two orientations disagree after the same leader."""

from dataclasses import dataclass
from math import fsum

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, reconstruct, rotate
from junqi.search import advance140, contact, horizon, matched, paired, paired_reserve
from junqi.search.paired_reply import check
from junqi.search.reflection import action, flip, reflected
from junqi.search.sampling import opening
from junqi.search.trade_arbiter import first

MODES = ("leader", "revision", "paired")
COUNT = 8
SEED = 17213


def mirror(v):
    """Reconstruct the opposite orientation with the same player's information."""
    check(v)
    h = [[s, i, j, c, a, b] for s, i, j, c, _, a, b in v.history]
    u = reconstruct(list(flip(opening(v))), 0, h[0][0] if h else 0, reflected(h))
    if (
        u.board != flip(v.board)
        or u.moved != flip(v.moved)
        or u.quiet != v.quiet
        or set(u.actions) != set(map(action, v.actions))
    ):
        raise ValueError("different observation after reflection")
    return u


@dataclass(frozen=True)
class Stages:
    before: Action
    advantage: Action
    horizon: Action
    contact: Action

    def moves(self):
        return (self.before, self.advantage, self.horizon, self.contact)

    def aligned(self):
        return Stages(*map(action, self.moves()))


@torch.no_grad()
def trace(actor, v, prior, *, require_final=True):
    """Observe the unmodified outer comparison. Exclude revised posteriors."""
    check(v)
    collected = []
    dist = actor.search._root(
        actor, v, prior, True, on_comparison=lambda *args: collected.append(args)
    )
    if len(collected) != 1:
        return None
    ev, pred, guard, before, ranked, after = collected[0]
    final = contact.reconsider(actor, v, ev, guard, pred, after)
    stages = tuple(first(v, row) for row in (before, ranked, after, final))
    if None in stages or (require_final and first(v, dist) != stages[-1]):
        return None
    return Stages(*stages), guard


def common(a, b):
    if a.before != b.before or a.contact == b.contact:
        return None
    if a.before == a.contact:
        return a.before, b.contact
    if a.before == b.contact:
        return a.before, a.contact
    return None


def safe(v, g, pair):
    return (
        not g.probes
        and not set(pair).intersection(g.hangs | g.losses)
        and horizon.permit(v, g, pair)
        and horizon.permit(v, g, pair[::-1])
    )


@dataclass(frozen=True)
class Offer:
    leader: Action
    revision: Action
    left: Stages
    right: Stages


@torch.no_grad()
def inspect(base, v, old, post):
    """Both calls start without a pending plan. Later play is never inspected."""
    if post != advance140.State() or len(v.history) > 1:
        return None, "plan"
    u = mirror(v)
    h = [[s, i, j, c, a, b] for s, i, j, c, _, a, b in u.history]
    other, op = base.step(opening(u), 0, len(h), h)
    if op != advance140.State():
        return None, "plan"
    if action(other) == old:
        return None, "agree"
    a, b = (trace(base.actor, z, neural_prior(base.actor, z)) for z in (v, u))
    if not a or not b or a[0].contact != old or b[0].contact != other:
        return None, "other"
    left, right = a[0], b[0].aligned()
    pair = common(left, right)
    if not pair:
        return None, "split" if left.before != right.before else "third"
    if not safe(v, a[1], pair) or not safe(u, b[1], tuple(map(action, pair))):
        return None, "unsafe"
    return Offer(*pair, left, right), "offer"


def margin(actor, v, pair, boards, weights=None):
    """Paired difference for the revision, regardless of the live orientation."""
    sims = list(matched.starts(v, *pair, boards))
    gains = []
    for k in range(2, 9):
        paired.advance(actor.search.replies if k <= 3 else actor, sims)
        if k in (4, 8):
            y = horizon.estimate(actor.search.outcome, sims)
            deltas = [b - a for a, b in zip(y[::2], y[1::2], strict=True)]
            if weights is None:
                gains.append(fsum(deltas) / len(boards))
            else:
                gains.append(fsum(w * d for w, d in zip(weights, deltas, strict=True)))
    return tuple(gains)


@torch.no_grad()
def forecast(base, v, pair, *, table=None):
    """Pool draws from both sides. Play both choices in both orientations."""
    u = mirror(v)
    if v.board > u.board:
        v, u = u, v
        pair = tuple(map(action, pair))

    def sample(z):
        return paired_reserve.sample(
            base.actor, base.base.nets, z, count=COUNT, seed=SEED
        )

    boards = sample(v) + [list(flip(b)) for b in sample(u)]
    if len(boards) != 2 * COUNT:
        raise ValueError("missing worlds")
    weights = None
    if table is not None:
        from junqi.search import opening_rank

        result = opening_rank.predict(base.actor.search, v, table)
        if result is not None:
            weights = opening_rank.weights(boards, v.history[0][1], result[1])
    return (
        margin(base.actor, v, pair, boards, weights),
        margin(
            base.actor,
            u,
            tuple(map(action, pair)),
            [list(flip(b)) for b in boards],
            weights,
        ),
    )


def prefer(gains):
    return fsum(x for row in gains for x in row) > 0


class Player:
    def __init__(self, base, mode="leader", *, table=None):
        if mode not in MODES:
            raise ValueError("unknown opening policy")
        self.base = base
        if table is not None and mode != "paired":
            raise ValueError("rank calibration requires paired evaluation")
        self.mode = mode
        self.table = table

    @torch.no_grad()
    def step(self, own, seat, first_side, h, pending=None):
        m, post = self.base.step(own, seat, first_side, h, pending)
        if len(h) > 1 or pending is not None or post != advance140.State():
            return m, post
        v = reconstruct(own, seat, first_side, h)
        offer, _ = inspect(self.base, v, rotate(m, seat), post)
        if not offer:
            return m, post
        use = self.mode == "revision" or (
            self.mode == "paired"
            and prefer(
                forecast(self.base, v, (offer.leader, offer.revision), table=self.table)
            )
        )
        return rotate(offer.revision if use else offer.leader, seat), post
