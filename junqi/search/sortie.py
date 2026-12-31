"""Reconsider one exposed quiet move, comparing both branches on the same armies."""

from math import fsum
from typing import NamedTuple

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models import exposure
from junqi.models.survivor import evidence
from junqi.search import bomb_plan, counter, recall
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired import advance
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sequence import covered, hypotheses
from junqi.search.tree import Simulation, estimates

MODES = ("sortie", "instant", "horizon")
MIN_RISK = 0.2
MAX_RETURN = -0.35


class Evaluation(NamedTuple):
    raw: float
    risk: float
    net: float
    early: float = 0.0
    late: float = 0.0


class Change(NamedTuple):
    move: tuple[int, int]
    reason: str
    comparison: Evaluation


def candidate(v, m):
    return (
        v.board[m[0]] >= 7
        and v.quiet < 48
        and -12 not in v.board
        and exposure.eligible(v.board, m)
    )


def options(actor, v, old, d, *, follow=False):
    g = d.guard
    if g.danger or g.forced or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return []
    safe = choices(v, guard=g) - g.waste - g.hangs - g.losses
    if old not in safe:
        return []
    if follow:
        # Preserve any existing three-reply proof. Only fall back if none exists.
        holds = d.check(v.actions, 3, True)
        if not holds:
            holds = d.check(v.actions, 2, True) - d.check(v.actions, 3, False)
        safe &= holds
    prior = neural_prior(actor, v)
    found = {}
    # At most one safe relocation and one move leaving the officer in place.
    for m in sorted(safe, key=lambda m: (-prior[v.actions.index(m)], m)):
        same = m[0] == old[0]
        if same in found or m == old or v.board[m[1]]:
            continue
        if recall.invader(v, m) is not None or not covered(v, old, m, g.known):
            continue
        if follow:
            return [m]
        if d.check([m], 3, True):
            found[same] = m
    return list(found.values())


@torch.no_grad()
def compare(actor, v, old, other, known):
    ev = Evidence(v.history, stable_sampling=True)
    raw = evidence(actor, v, ev)
    targets = {}
    for a, r in exposure.paths(v.board, old):
        ranks = sorted(known[a])
        if not any(r < q <= 9 for q in ranks):
            continue
        p = raw[ORIGINS.index(ev.at[a])].tolist()
        denom = fsum(p[q - 1] for q in ranks)
        weights = [p[q - 1] / denom for q in ranks]
        risk = fsum(w for q, w in zip(ranks, weights, strict=True) if r < q <= 9)
        targets[a] = (risk, ranks, weights)
    cell = max(targets, key=lambda a: (targets[a][0], a))
    _, ranks, weights = targets[cell]
    boards = hypotheses(actor, v, cell, ranks)
    if not boards:
        return []
    actions = [old, *other]
    sims = []
    for b in boards:
        for action in actions:
            s = Simulation(b, v.history)
            s.move(action)
            sims.append(s)
    gains = []
    for ply in range(2, 17):
        advance(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (8, 16):
            values = torch.tensor(
                list(estimates(actor.search, sims)), dtype=torch.float64
            )
            by_rank = values.reshape(len(weights), -1, len(actions)).mean(1)
            avg = torch.tensor(weights, dtype=torch.float64) @ by_rank
            gains.append((avg[1:] - avg[0]).tolist())
    return list(zip(*gains, strict=True))


@torch.no_grad()
def consider(actor, v, old, nets, modes):
    check(v)
    if old not in v.actions or not set(modes) <= set(MODES):
        raise ValueError("invalid proposal or strategy")
    if not candidate(v, old):
        return {}
    x = exposure.encode(actor, v, old)
    if x is None:
        return {}
    risk, net = exposure.predict(nets, torch.tensor([x]))
    if risk.item() < MIN_RISK:
        return {}
    d = Defence(v)
    alternatives = options(actor, v, old, d)
    if not alternatives:
        return {}
    score = Evaluation(x[0], risk.item(), net.item())
    out = {}
    for mode in modes:
        if mode != "instant" and score.net > MAX_RETURN:
            continue
        m = alternatives[0]
        evaluation = score
        if mode == "sortie":
            gains = compare(actor, v, old, alternatives, d.guard.known)
            if not gains:
                continue
            k = max(range(len(gains)), key=lambda j: min(gains[j]))
            if min(gains[k]) <= 0:
                continue
            m = alternatives[k]
            evaluation = score._replace(early=gains[k][0], late=gains[k][1])
        out[mode] = Change(m, "relocate" if m[0] == old[0] else "wait", evaluation)
    return out


def decide(actor, nets, v, state=bomb_plan.EMPTY, *, mode="sortie"):
    check(v)
    _, ref, _ = recall.decide(actor, v, state.defence)
    if state == bomb_plan.EMPTY and ref.kind == "base":
        pick = consider(actor, v, ref.move, nets, [mode]).get(mode)
        if pick:
            return ref, pick.move, bomb_plan.State(counter.EMPTY, True), pick
    return ref, ref.move, bomb_plan.State(ref.state, state.used), None


class SortiePlayer(recall.RecallPlayer):
    def __init__(self, base, weights):
        super().__init__(base)
        self.models = exposure.load(weights)

    def step(self, own, side, first, events, state=bomb_plan.EMPTY):
        v = reconstruct(own, side, first, events)
        _, m, nxt, _ = decide(self.actor, self.models, v, state)
        return rotate(m, side), nxt
