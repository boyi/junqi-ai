"""After a quiet wait, follow the actual threatening pieces for one enemy reply."""

from typing import NamedTuple

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models import exposure
from junqi.search import bomb_plan, counter, recall, sortie
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sequence import covered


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
    g = d.guard
    if not set(previous).intersection(threats(v, old, g.known)):
        return
    if g.danger or g.forced or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return
    safe = choices(v, guard=g) - g.waste - g.hangs - g.losses
    if old not in safe:
        return
    x = exposure.encode(actor, v, old)
    risk, net = exposure.predict(nets, torch.tensor([x]))
    if risk.item() < sortie.MIN_RISK or net.item() > sortie.MAX_RETURN:
        return
    # Preserve every existing three-reply proof. If none exists anywhere,
    # require a two-reply proof and reject a certified loss at depth three.
    holds = d.check(v.actions, 3, True)
    if not holds:
        holds = d.check(v.actions, 2, True) - d.check(v.actions, 3, False)
    prior = neural_prior(actor, v)
    for m in sorted(safe & holds, key=lambda m: (-prior[v.actions.index(m)], m)):
        if m == old or v.board[m[1]] or recall.invader(v, m) is not None:
            continue
        if covered(v, old, m, g.known):
            score = sortie.Evaluation(x[0], risk.item(), net.item())
            return sortie.Change(m, "protect", score)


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
