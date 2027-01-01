"""Settle an uncertain attack against its original quiet rival, once per game."""

from dataclasses import dataclass, field
from math import fsum

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, reconstruct, rotate
from junqi.search import advantage, attack, blockade, horizon, monotone
from junqi.search.advance140 import State
from junqi.search.decline_trade import uncertain
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import supported

TAGS = (advantage.PROPOSAL, advantage.CHECK, *(f"evidence-{i}" for i in range(6)))
MODES = ("incumbent", "twice", "consensus")


def opportunity(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    i, j = old
    return (
        v.quiet < 24
        and 1 <= v.board[i] <= 8
        and v.board[j] == -13
        and 2 <= mobile(v.board, 0) <= 10
        and uncertain(v.board[i], supported(Evidence(v.history))[j])
    )


def first(v, dist):
    high = max(dist)
    if dist.count(high) == 1:
        return v.actions[dist.index(high)]
    return None


@dataclass(frozen=True)
class Offer:
    hit: Action
    wait: Action
    movers: int
    initial: Action
    ranked: Action
    gains: tuple[float, ...]
    risks: tuple[float, ...]

    def use(self, mode, limit):
        if mode not in MODES or limit not in (6, 10):
            raise ValueError("invalid review settings")
        if self.movers > limit:
            return False
        if mode == "consensus":
            return (
                max(self.risks) <= 0
                and sum(x > 0 for x in self.gains) >= 6
                and fsum(self.gains) > 0
            )
        if max(self.risks[:2]) > 0:
            return False
        if mode == "incumbent" and self.initial == self.wait:
            # 154 applied the two-batch veto to changing the initial leader.
            return not all(
                g < 0 and r >= 0
                for g, r in zip(self.gains[:2], self.risks[:2], strict=True)
            )
        return min(self.gains[:2]) > 0


def compare(actor, v, hit, weights, ev, pred, g, before, ranked, after):
    if first(v, after) != hit or g.probes:
        return
    pair = advantage.shortlist(v, g, before)
    if not pair or hit not in pair or first(v, ranked) not in pair:
        return
    wait = pair[1 - pair.index(hit)]
    if (
        v.board[wait[1]]
        or wait in g.hangs
        or wait not in g.allowed
        or not horizon.permit(v, g, (hit, wait))
        or attack.prove(v, g.known)[1]
        or blockade.analyze(v, hit).can_win
        or blockade.analyze(v, wait).can_lose
    ):
        return
    # Keep the orientation fixed. The first action is always the actual
    # proposed attack, even if the old comparator promoted it from second.
    gains, risks = [], []
    for tag in TAGS:
        x = advantage.features(actor, v, ev, pred, before, (hit, wait), tag)
        if x is None:
            return
        gains.append(advantage.score(weights, x))
        risks.append(x[advantage.RAID])
    return Offer(
        hit,
        wait,
        mobile(v.board, 0),
        pair[0],
        first(v, ranked),
        tuple(gains),
        tuple(risks),
    )


@dataclass(frozen=True)
class Pending:
    base: State = field(default_factory=State)
    changed: bool = False


class Player:
    """Leave the 140 actor, search, opponent and continuation state untouched."""

    def __init__(self, base, weights, *, mode="consensus", limit=6):
        self.base = base
        self.actor = base.actor
        self.weights = monotone.validate(weights, "net")[0]
        if mode not in MODES or limit not in (6, 10):
            raise ValueError("invalid review settings")
        self.mode = mode
        self.limit = limit

    @torch.no_grad()
    def inspect(self, v, old):
        if not opportunity(v, old):
            return
        records = []

        def save(*args):
            records.append(args)

        # Only at a candidate position. Use the very same private root
        # (including the prior) that the ordinary policy used.
        dist = self.actor.search._root(
            self.actor, v, neural_prior(self.actor, v), True, on_comparison=save
        )
        if len(records) == 1 and first(v, dist) == old:
            return compare(self.actor, v, old, self.weights, *records[0])

    @torch.no_grad()
    def step(self, own, seat, f, h, state=None):
        state = state or Pending()
        raw, z = self.base.step(own, seat, f, h, state.base)
        if state.changed or state.base != State() or z != State():
            return raw, Pending(z, state.changed)
        v = reconstruct(own, seat, f, h)
        old = rotate(raw, seat)
        if v.board[old[1]] == -13 and mobile(v.board, 0) <= self.limit:
            offer = self.inspect(v, old)
            if offer and offer.use(self.mode, self.limit):
                return rotate(offer.wait, seat), Pending(z, True)
        return raw, Pending(z)
