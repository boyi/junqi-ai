"""Before moving a blocker, replay the arrival with and without an engineer."""

from dataclasses import dataclass

import torch

from junqi.agents.inference import probabilities
from junqi.search import mine_guard, rail_alarm, rail_intent
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import token_support


def vacates(v, old):
    """The arrival cannot reach the mine until our intended quiet move."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    if not v.history:
        return False
    side, _, x, *_ = v.history[-1]
    return (
        side == 1
        and mine_guard.exposed(v.board, old, v.quiet, x)
        and not rail_alarm.reaches(v.board, x, v.board.index(12) - 5)
    )


def choices(v, old):
    if not vacates(v, old):
        return []
    return mine_guard.options(v, old, all_arrivals=True)


@dataclass(frozen=True)
class Votes:
    prior: float
    yes: int
    no: int
    pairs: int

    def accepts(self, yes, no):
        # Keep both criteria from the existing 135 study. The estimate is
        # evidence for acting, not a calibrated probability of the true rank.
        sample = rail_intent.Reading(0, self.prior, (yes, no), (0, 0), 0)
        return sample.accepts("search") and sample.accepts("belief")

    def decision(self):
        """Stop only if every completion of the unobserved votes agrees."""
        left = rail_intent.COUNT - self.pairs
        if not self.accepts(self.yes + left, self.no):
            return False
        if self.accepts(self.yes, self.no + left):
            return True
        return None


def matches(actor, v, army):
    other, observed = rail_intent.opponent(v, army)
    p = probabilities(actor, other)
    return int(other.actions[p.index(max(p))] == observed)


@torch.no_grad()
def read(actor, v, *, full=False):
    check(v)
    if not v.history or v.history[-1][0] != 1 or v.board[v.history[-1][2]] != -13:
        raise ValueError("expected a surviving enemy arrival")
    x = v.history[-1][2]
    evidence = Evidence(v.history)
    ranks = token_support(evidence)[evidence.at[x]]
    if 1 not in ranks:
        raise ValueError("infeasible engineer")
    if len(ranks) == 1:
        return True, None
    rows = actor.search.distribution(evidence, v.history).tolist()
    votes = None
    for p, engineer, other in rail_intent.pairs(v, x, rows, rail_intent.COUNT):
        if votes is None:
            votes = Votes(p, 0, 0, 0)
        if not full and votes.decision() is not None:
            break
        votes = Votes(
            p,
            votes.yes + matches(actor, v, engineer),
            votes.no + matches(actor, v, other),
            votes.pairs + 1,
        )
    return votes.decision(), votes


class Player(mine_guard.Player):
    """Use the 181 plan and release check for both kinds of threat."""

    def __init__(self, base, *, unconditional=False):
        super().__init__(base, recheck=True)
        self.unconditional = unconditional

    def entry(self, v, old):
        if not vacates(v, old):
            return super().entry(v, old)
        pool = mine_guard.options(v, old, all_arrivals=True)
        if pool and (self.unconditional or read(self.actor, v)[0]):
            return pool
        return []
