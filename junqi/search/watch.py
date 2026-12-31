"""Keep an uncertain attacker in view for two decisions after a retreat."""

from math import fsum
from typing import NamedTuple

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models.commander import encode
from junqi.models.locator import predict
from junqi.models.survivor import evidence
from junqi.search import bomb_plan, commander, counter, recall
from junqi.search.evidence import Evidence
from junqi.search.exchange import trade
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sequence import covered


class State(NamedTuple):
    plan: bomb_plan.State = bomb_plan.EMPTY
    token: int = -1
    turns: int = 0


EMPTY = State()


@torch.no_grad()
def repeat(actor, nets, v, old, token):
    """Only intervene when the *current* risk still outweighs the exchange."""
    check(v)
    i, j = old
    if old not in v.actions or not commander.candidate(v, old):
        return
    e = Evidence(v.history, stable_sampling=True)
    if e.at.get(j) != token:
        return
    d = Defence(v)
    g = d.guard
    if g.wins or g.mates or g.forced or g.danger or 9 not in g.known[j]:
        return
    position = encode(actor, v, j)
    if position is None:
        return
    x, k, base = position
    odds = predict(nets, x[None])[0]
    p = commander.revise(evidence(actor, v, e), odds)[k].tolist()
    gain = fsum(
        p[r - 1] * trade(v.board[i], r, actor.search.material) for r in g.known[j]
    )
    if gain >= 0:
        return
    safe = choices(v, guard=g) - g.hangs - g.losses - g.waste
    if old not in safe:
        return
    prior = neural_prior(actor, v)
    for m in sorted(safe, key=lambda m: (-prior[v.actions.index(m)], m)):
        if v.board[m[1]] or not covered(v, old, m, g.known):
            continue
        if recall.invader(v, m) is None and d.check([m], 3, True):
            return commander.Change(
                m, "defer", commander.Score(base, float(odds[k]), gain, 0.0)
            )


def decide(actor, nets, v, state=EMPTY):
    check(v)
    ref, m, nxt, pick = commander.decide(actor, nets, v, state.plan)
    if pick and pick.reason == "withdraw":
        token = Evidence(v.history).at[ref.move[1]]
        return ref, m, State(nxt, token, 2), pick
    if (
        state.turns
        and state.plan.used
        and state.plan.defence == counter.EMPTY
        and ref.kind == "base"
    ):
        action = repeat(actor, nets, v, ref.move, state.token)
        if action:
            m, pick = action.move, action
        if state.turns > 1:
            return ref, m, State(nxt, state.token, state.turns - 1), pick
    return ref, m, State(nxt), pick


class WatchPlayer(commander.CommanderPlayer):
    def step(self, own, side, first, events, state=EMPTY):
        v = reconstruct(own, side, first, events)
        _, m, nxt, _ = decide(self.actor, self.models, v, state)
        return rotate(m, side), nxt
