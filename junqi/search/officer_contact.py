"""One speculative officer contact per game. Never suspend an existing plan."""

from dataclasses import dataclass, replace

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, View, reconstruct, rotate
from junqi.models.battle202 import beliefs, encode, threats
from junqi.search import horizon, intercept
from junqi.search.advance140 import Promise, State
from junqi.search.evidence import combat
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.root_choice import idle
from junqi.search.safety import choices


@dataclass(frozen=True)
class Option:
    attack: Action
    quiet: Action
    features: tuple


def consider(actor, v, m):
    check(v)
    if m not in v.actions:
        raise ValueError("invalid proposal")
    i, j = m
    if (
        len(v.history) < 30
        or v.quiet >= 24
        or not 2 <= v.board[i] <= 9
        or v.board[j] != -13
        or j in BASES
    ):
        return
    d = Defence(v)
    g = d.guard
    outcomes = {combat(v.board[i], r) for r in g.known[j]}
    if g.danger or g.forced or g.probes or 2 not in outcomes or len(outcomes) < 2:
        return
    quiet = relocate(actor, v, m, d)
    if quiet is not None:
        ev, rows = beliefs(actor.search, v)
        return Option(m, quiet, tuple(encode(v, ev, rows, m)))


def relocate(actor, v, m, d):
    """Select the highest-prior immediate shelter passing the defence checks."""
    g = d.guard
    i = m[0]
    legal = choices(v, guard=g)
    if m not in legal:
        return
    # A candidate must save this very officer in every supported deployment,
    # even against an engineer turning a corner. Keep the original flag checks.
    possible = {x: dict.fromkeys(ranks, 1.0) for x, ranks in g.known.items()}
    pool = sorted(
        (x, y)
        for x, y in legal - g.hangs - g.losses
        if x == i
        and not v.board[y]
        and y not in BASES
        and not threats(v.board, x, y, possible)
    )
    safe = intercept.holds(d, pool, 2)
    if not safe:
        return
    pi = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    for quiet in sorted(safe, key=lambda a: (-pi[a], a)):
        if horizon.permit(v, g, (m, quiet)):
            return quiet


def avoid(p):
    return p[3] + 0.5 * p[1] >= 0.35


@torch.no_grad()
def accept(option, model=None):
    if model is None:
        return avoid(option.features[:4])
    x = torch.tensor([option.features], dtype=torch.float32)
    return avoid(model(x).softmax(1)[0].tolist())


@dataclass(frozen=True)
class Trial:
    v: View
    option: Option
    pending: object
    post: State

    def alternate(self):
        q = self.option.quiet
        return q, replace(self.post, promise=Promise(self.v, q))


class Player:
    """Use a new player for each match and physical seat, sharing only weights."""

    propose = staticmethod(consider)

    def __init__(self, base, decide):
        self.base = base
        self.decide = decide
        self.trial = None

    @torch.no_grad()
    def step(self, own, seat, f, h, pending=None):
        a, post = self.base.step(own, seat, f, h, pending)
        if (
            self.trial is not None
            or len(h) < 30
            or not idle(pending)
            or not isinstance(post, State)
            or not idle(post)
        ):
            return a, post
        v = reconstruct(own, seat, f, h)
        proposal = self.propose(self.base.actor, v, rotate(a, seat))
        if proposal is not None:
            self.trial = Trial(v, proposal, pending, post)
            if self.decide(proposal):
                m, state = self.trial.alternate()
                return rotate(m, seat), state
        return a, post
