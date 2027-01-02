"""Reserve a forcing reply even if the opposing policy assigns it zero weight."""

from dataclasses import dataclass

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, reconstruct, rotate
from junqi.search import (
    advance140,
    attack_cost,
    exit_cost,
    margin,
    paired_reserve,
    pursuit,
    pursuit_trap,
)
from junqi.search import chase_intent as intent
from junqi.search.clean_capture import conceded, threats
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard, after
from junqi.search.sampling import opening


@dataclass(frozen=True)
class Change:
    old: Action
    new: Action
    chase: Action | None
    lost_contacts: int


MODES = ("wide", "filtered", "robust", "double")


def exposed(base, v, move, chase, *, strict, robust=False):
    """Check the actual frozen continuation, never the contents of an enemy army."""
    own = opening(v)
    public = [(*e[:4], *e[5:]) for e in v.history]
    public.extend(((0, *move, 0, -1, -1), (1, *chase, 0, -1, -1)))
    first = public[0][0]
    after = reconstruct(own, 0, first, public)
    if not after.actions:
        return True
    response, _ = base.step(own, 0, first, public)
    g = Guard(after, Evidence(after.history))
    i, j = response
    if not after.board[j]:
        if strict and robust:
            # Each officer can be taken by a different compatible attacker.
            # This upper bound need not be a jointly possible layout.
            worst = {
                x: {max(officers): 1.0}
                for x, ranks in g.known.items()
                if (officers := [r for r in ranks if 6 <= r <= 9])
            }
            return bool(margin.exposed(g, worst, response))
        return bool(conceded(g, response))
    # Demand evidence to abandon the original. For a rescue, require the
    # counterattack to avoid a unilateral loss against every compatible rank.
    loses = [combat(after.board[i], r) == 2 for r in g.known[j]]
    return any(loses) if strict else 5 <= after.board[i] <= 8 and all(loses)


def select(base, v, g, old, ranked, *, robust):
    """Keep attacks where possible, then prefer blocking the chase outright."""
    forcing = pursuit_trap.traps(g, old)
    chase = next(
        (r for r in sorted(forcing) if exposed(base, v, old, r, strict=False)),
        None,
    )
    if chase is None:
        return
    contacts = attack_cost.contacts(g, old)
    choices = []
    for k, move in enumerate(ranked):
        lost = len(contacts - attack_cost.contacts(g, move))
        replies = sorted(exit_cost.allows(g, move, forcing))
        choices.append((lost, len(replies), k, move, replies))
    for lost, _, _, move, replies in sorted(choices):
        if all(
            not exposed(base, v, move, r, strict=True, robust=robust) for r in replies
        ):
            return Change(old, move, chase, lost)


@torch.no_grad()
def propose(base, v, old, *, robust=True):
    change = None

    def choose(view, guard, move, candidates):
        nonlocal change
        change = select(base, view, guard, move, candidates, robust=robust)
        return change.new if change else None

    pursuit_trap.prevent(base.actor, v, old, select=choose)
    return change


def justified(predictor, v, old, first, base):
    """Discount a warning only with evidence the rival plays like the simulator."""
    need = intent.REQUIRED
    if intent.agreements(predictor, v, stop=need) < need:
        return True
    # Test each distinct reply at most once. A vote is only relevant if it
    # predicts a chase that the actual defender would fail to meet.
    forcing = pursuit_trap.traps(Guard(v, Evidence(v.history)), old)
    failures = {first: True}
    samples = paired_reserve.sample(
        predictor.actor, predictor.base.nets, v, seed=intent.SEED, count=intent.DRAWS
    )
    if len(samples) != intent.DRAWS:
        raise ValueError("incomplete chase sample")
    votes = 0
    for k, b in enumerate(samples, 1):
        r = intent.reply(predictor, v, b, old)
        if r in forcing:
            if r not in failures:
                failures[r] = exposed(base, v, old, r, strict=False)
            votes += failures[r]
        if votes * 2 >= len(samples):
            return True
        if (votes + len(samples) - k) * 2 < len(samples):
            return False


def possible_losses(guard, move):
    """Individually possible free captures. The attackers need not coexist."""
    strongest = {}
    board = after(guard.possible, *move)
    for i, ranks in guard.known.items():
        # No engineer turns on a hypothetical officer's railway move.
        # A mine is an immobile placeholder for every non-attacker.
        top = max((r for r in ranks if 6 <= r <= 9), default=11)
        strongest[i] = {top}
        board[i] = -top
    return threats(board, strongest)


def double_threat(actor, v, old):
    """Avoid multiple distinct exposures without abandoning any attack contact."""
    if not margin.eligible(v, old, whole=True) or sum(5 <= r <= 8 for r in v.board) < 2:
        return
    g = Guard(v, Evidence(v.history))
    if g.forced or g.probes or g.danger:
        return
    risks = possible_losses(g, old)
    if len({i for i, _ in risks}) < 2 or len({j for _, j in risks}) < 2:
        return
    keep = attack_cost.contacts(g, old)
    options = [
        a
        for a in v.actions
        if a != old
        and not v.board[a[1]]
        and a in g.allowed
        and not possible_losses(g, a)
        and keep <= attack_cost.contacts(g, a)
        and not pursuit_trap.traps(g, a)
    ]
    if not options:
        return
    safe = pursuit.screen(v, old, options)
    if safe:
        prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
        new = max((a for a in options if a in safe), key=prior.__getitem__)
        return Change(old, new, None, 0)


class Player:
    """Wrap 182. A quiet, uncommitted move is the only point of intervention."""

    def __init__(self, base, predictor, *, mode="robust"):
        if mode not in MODES or (mode != "wide" and predictor is None):
            raise ValueError("invalid chase configuration")
        self.mode = mode
        self.predictor = predictor
        self.base = base
        self.actor = base.actor

    def proposal(self, v, old):
        item = propose(self.base, v, old, robust=self.mode in ("robust", "double"))
        if (
            item
            and self.mode != "wide"
            and not justified(self.predictor, v, old, item.chase, self.base)
        ):
            item = None
        if item is None and self.mode == "double":
            return double_threat(self.actor, v, old)
        return item

    def step(self, own, seat, first, h, pending=None):
        move, post = self.base.step(own, seat, first, h, pending)
        empty = advance140.State()
        if (pending is None or pending == empty) and post == empty:
            v = reconstruct(own, seat, first, h)
            change = self.proposal(v, rotate(move, seat))
            if change:
                return rotate(change.new, seat), post
        return move, post
