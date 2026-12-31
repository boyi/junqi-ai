"""After a quiet wait, follow the actual threatening pieces for one enemy reply."""

from typing import NamedTuple

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.models import exposure
from junqi.search import bomb_plan, counter, sortie
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


class State(NamedTuple):
    plan: bomb_plan.State = bomb_plan.EMPTY
    officer: int = -1
    threats: tuple[int, ...] = ()


EMPTY = State()


def threats(v, m, known):
    tokens = Evidence(v.history).at
    return tuple(
        sorted(
            tokens[a]
            for a, r in exposure.paths(v.board, m)
            if any(r < q <= 9 for q in known[a])
        )
    )


def protect(actor, nets, v, old, previous):
    check(v)
    if old not in v.actions or not sortie.candidate(v, old):
        return
    d = Defence(v)
    if not set(previous).intersection(threats(v, old, d.guard.known)):
        return
    x = exposure.encode(actor, v, old)
    if x is None:
        return
    risk, net = exposure.predict(nets, torch.tensor([x]))
    if risk.item() < sortie.MIN_RISK or net.item() > sortie.MAX_RETURN:
        return
    moves = sortie.options(actor, v, old, d, follow=True)
    if moves:
        score = sortie.Evaluation(x[0], risk.item(), net.item())
        return sortie.Change(moves[0], "protect", score)


def decide(actor, nets, v, state=EMPTY):
    ref, m, plan, pick = sortie.decide(actor, nets, v, state.plan, mode="horizon")
    if pick and pick.reason == "wait":
        tokens = threats(v, ref.move, Defence(v).guard.known)
        return ref, m, State(plan, ref.move[0], tokens), pick
    if (
        state.plan.used
        and state.plan.defence == counter.EMPTY
        and ref.kind == "base"
        and ref.move[0] == state.officer
    ):
        pick = protect(actor, nets, v, ref.move, state.threats)
        if pick:
            m = pick.move
    return ref, m, State(plan), pick


class FollowPlayer(sortie.SortiePlayer):
    def step(self, own, side, first, events, state=EMPTY):
        v = reconstruct(own, side, first, events)
        _, m, nxt, _ = decide(self.actor, self.models, v, state)
        return rotate(m, side), nxt
