"""Use an empirical prior over entire opening armies and a masked return head."""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from math import fsum
from random import Random
from zlib import crc32

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.models.early_value import STEPS, predict
from junqi.search import advance140, horizon, matched, paired, paired_reserve
from junqi.search import opening_vote as vote
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.reflection import action, flip, reflected
from junqi.search.sampling import opening


class Bank:
    """Once per historical half. Do not index by results or the other half."""

    def __init__(self, played):
        self.openers = defaultdict(list)
        for half, move in sorted(played.items()):
            if (
                len(half) != 30
                or not 0 <= move[0] < 30
                or not 1 <= -half[move[0]] <= 10
            ):
                raise ValueError("invalid opening")
            self.openers[None].append(half)
            self.openers[move].append(half)

    def draw(self, v, count):
        check(v)
        if len(v.history) > 1 or (v.history and v.history[0][0] != 1):
            raise ValueError("expected our opening turn")
        obs = v.history[0][1:3] if v.history else None
        candidates = self.openers.get(obs, ())
        if obs is not None:
            ev = Evidence(v.history)
            candidates = [
                h for h in candidates if all(-h[i] in q for i, q in ev.options.items())
            ]
        rng = Random(crc32(repr((17313, v.board, v.history)).encode()))
        n = min(count, len(candidates))
        own = tuple(opening(v)[30:])
        selected = [list(h + own) for h in rng.sample(candidates, n)]
        # matched.starts replays the public event and verifies the complete view.
        return selected


def draws(base, v, u, bank):
    def get(z):
        selected = bank.draw(z, vote.COUNT) if bank is not None else []
        n = len(selected)
        if n == vote.COUNT:
            return selected, n
        normal = paired_reserve.sample(
            base.actor, base.base.nets, z, count=vote.COUNT, seed=vote.SEED
        )
        if len(normal) != vote.COUNT:
            raise ValueError("missing worlds")
        return selected + normal[n:], n

    a, n = get(v)
    b, k = get(u)
    return a + [list(flip(h)) for h in b], n + k


@dataclass(frozen=True)
class Projection:
    # Two orientations, two depths in each, always revision minus leader.
    public: tuple
    original: tuple
    # For diagnostics only. Events in the original view, leader then revision.
    replies: tuple
    archived: int


def masked(models, sims):
    views = [s.decision() for s in sims if not s.game.is_terminal()]
    values = iter(predict(models, views))
    return [
        (s.game.get_rewards()[0] + 1) / 2 if s.game.is_terminal() else next(values)
        for s in sims
    ]


def margin(y):
    return fsum(b - a for a, b in zip(y[::2], y[1::2], strict=True)) / (len(y) // 2)


def rollout(actor, models, v, moves, boards, audit, *, policy=None):
    if models is None:
        if policy is not None:
            raise ValueError("distilled replies require a masked critic")
        if audit:
            raise ValueError("both critics required for diagnostics")
        return (), vote.margin(actor, v, moves, boards), ()
    sims = list(matched.starts(v, *moves, boards))
    new, old = [], []
    for k in range(2, models[0].steps[-1] + 1):
        if policy is None:
            paired.advance(actor.search.replies if k <= 3 else actor, sims)
        else:
            policy.advance(actor, sims)
        if k in models[0].steps:
            new.append(margin(masked(models, sims)))
        if audit and k in STEPS:
            old.append(margin(horizon.estimate(actor.search.outcome, sims)))
    line = tuple(s.prefix[:2] for s in sims) if audit else ()
    return tuple(new), tuple(old), line


@torch.no_grad()
def forecast(base, models, bank, v, moves, *, audit=False, policy=None):
    """Average before choosing. The old critic may only use simulated boards."""
    check(v)
    u = vote.mirror(v)
    swapped = v.board > u.board
    if swapped:
        v, u = u, v
        moves = tuple(map(action, moves))
    boards, n = draws(base, v, u, bank)
    run = rollout if policy is None else partial(rollout, policy=policy)
    new, old, replies = [], [], [[], []]
    for t, (z, ms, army) in enumerate(
        (
            (v, moves, boards),
            (u, tuple(map(action, moves)), [list(flip(b)) for b in boards]),
        )
    ):
        values, before, lines = run(base.actor, models, z, ms, army, audit)
        new.append(values)
        old.append(before)
        for k, line in enumerate(lines):
            replies[k % 2].append(
                tuple(map(tuple, reflected(line))) if bool(t) != swapped else line
            )
    return Projection(tuple(new), tuple(old), tuple(tuple(r) for r in replies), n)


class Player:
    """The replacement is confined to the same two safe root moves as in 172."""

    def __init__(self, base, models, bank, *, policy=None):
        self.policy = policy
        self.base, self.models, self.bank = base, models, bank

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        old, post = self.base.step(own, seat, first, h, pending)
        if len(h) > 1 or pending is not None or post != advance140.State():
            return old, post
        v = reconstruct(own, seat, first, h)
        offer, _ = vote.inspect(self.base, v, rotate(old, seat), post)
        if offer is None:
            return old, post
        ms = (offer.leader, offer.revision)
        project = (
            forecast if self.policy is None else partial(forecast, policy=self.policy)
        )
        values = project(self.base, self.models, self.bank, v, ms)
        gains = values.original if self.models is None else values.public
        return rotate(ms[int(vote.prefer(gains))], seat), post
