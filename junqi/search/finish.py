"""113. Learn which move to examine first. Only a public proof can commit it."""

from dataclasses import dataclass

from junqi._engine import finish_line, forced_lines
from junqi.agents.inference import probabilities
from junqi.envs.game import Action, View, reconstruct, rotate
from junqi.models import finisher
from junqi.models.policy import load_actor
from junqi.search import approach, quiet
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import opening, supported


@dataclass(frozen=True)
class Attack:
    previous: View
    move: Action
    masks: tuple[int, ...]
    remaining: int
    fuel: int


def eligible(board):
    return -12 in board and sum(x < 0 for x in board) <= 7


def opportunity(v):
    return (
        eligible(v.board)
        and not any(v.board[j] == -12 for _, j in v.actions)
        and any(j < 15 for _, j in v.actions)
    )


def start(model, v, old, *, fuel=4000, depth=4):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if not opportunity(v):
        return None
    known = supported(Evidence(v.history))
    masks = [0] * 60
    for i, rs in known.items():
        masks[i] = sum(1 << r for r in rs)
    if old in forced_lines(v.board, masks, v.quiet, 3)[1]:
        return None
    order = finisher.order(model, v, known) if model is not None else []
    move, _ = finish_line(v.board, masks, v.quiet, depth, order, fuel)
    if move is None:
        return None
    return Attack(v, move, tuple(masks), depth - 1, fuel)


def resume(v, plan):
    check(v)
    events = v.history
    if (
        not 1 <= plan.remaining <= 4
        or len(events) < 2
        or events[:-2] != plan.previous.history
        or events[-2][:3] != (0, *plan.move)
        or events[-1][0] != 1
        or opening(v) != opening(plan.previous)
    ):
        raise ValueError("stale attack")
    masks = approach.project(plan, v)
    m, _ = finish_line(v.board, masks, v.quiet, plan.remaining, [], plan.fuel)
    if m is None:
        raise ArithmeticError("missing continuation")
    return Attack(v, m, masks, plan.remaining - 1, plan.fuel)


class FinishPlayer:
    """Use a separate state per player and start each match with no state."""

    def __init__(self, base, path):
        self.actor = load_actor(base)
        self.net = finisher.load(path)

    def step(self, own, side, first, events, pending=None):
        v = reconstruct(own, side, first, events)
        if isinstance(pending, Attack):
            plan = resume(v, pending)
        else:
            p = probabilities(self.actor, v)
            proposal = quiet.decide(self.actor, v, v.actions[p.index(max(p))], pending)
            plan = start(self.net, v, proposal.move)
            if plan is None:
                return rotate(proposal.move, side), proposal.pending
        return rotate(plan.move, side), plan if plan.remaining else None
