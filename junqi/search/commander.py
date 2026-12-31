"""Use a commander location forecast to reconsider one exposed attack."""

from math import fsum
from typing import NamedTuple

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models.commander import encode
from junqi.models.locator import load, predict
from junqi.models.survivor import evidence
from junqi.search import bomb_plan, counter, recall
from junqi.search.evidence import Evidence
from junqi.search.exchange import trade
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sequence import covered

MODES = ("track", "base", "shift", "search")
MIN_RISK = 0.40
RISE = 0.10


class Score(NamedTuple):
    base: float
    estimate: float
    old_gain: float
    gain: float


class Change(NamedTuple):
    move: tuple[int, int]
    reason: str
    comparison: Score


def candidate(v, m):
    i, j = m
    return (
        5 <= v.board[i] <= 8
        and v.board[j] == -13
        and v.moved[j]
        and -12 not in v.board
        and v.quiet < 60
    )


def revise(raw, odds):
    """Preserve the other ranks' conditional ratios at each token.

    A marginal approximation. As before, the search sampler enforces the
    whole inventory on each hypothetical board.
    """
    if (
        raw.shape != (25, 12)
        or odds.shape != (25,)
        or not torch.isfinite(raw).all()
        or not torch.isfinite(odds).all()
        or (raw < 0).any()
        or (odds < 0).any()
        or (odds > 1).any()
        or abs(float(odds.sum()) - 1) > 1e-5
        or ((odds > 0) & (raw[:, 8] == 0)).any()
    ):
        raise ValueError("invalid commander probabilities")
    result = raw.clone()
    result[:, 8] = 0
    rest = result.sum(1)
    if ((rest == 0) & (odds < 1)).any():
        raise ValueError("required commander lost its support")
    result *= ((1 - odds) / rest.clamp_min(1e-30))[:, None]
    result[:, 8] = odds
    return result


def alternatives(actor, v, old, defence, raw, dist, pivot, mode):
    i, j = old
    g = defence.guard
    cost = actor.search.material
    options = choices(v, guard=g) - g.hangs - g.losses - g.waste
    if old not in options:
        return
    prob = dist[pivot].tolist()

    def expected(m):
        if m[1] != j:
            return 0.0
        return fsum(
            prob[r - 1] * trade(v.board[m[0]], r, cost) for r in sorted(g.known[j])
        )

    old_gain = expected(old)
    if old_gain >= 0:
        return
    if mode == "search":
        # Require the unmodified inference path to reproduce the original
        # move before comparing a change to the distribution.
        prior = neural_prior(actor, v)

        def best(rows):
            weights = actor.search._root(actor, v, prior, True, revised=rows.tolist())
            return v.actions[weights.index(max(weights))]

        if best(raw) != old:
            return
        moves = [best(dist)]
    else:
        upgrades = [
            m for m in sorted(options) if m[1] == j and v.board[m[0]] > v.board[i]
        ]
        upgrades.sort(key=lambda m: -expected(m))
        retreats = [
            m for m in v.actions if m in options and m[0] == i and not v.board[m[1]]
        ]
        prior = neural_prior(actor, v)
        retreats.sort(key=lambda m: -prior[v.actions.index(m)])
        moves = upgrades + retreats
    for m in moves:
        a, b = m
        if m not in options or m == old:
            continue
        if b == j:
            if v.board[a] <= v.board[i] or expected(m) <= old_gain:
                continue
            kind = "bomb" if v.board[a] == 10 else "officer"
        else:
            if (
                v.board[b]
                or not covered(v, old, m, g.known)
                or recall.invader(v, m) is not None
            ):
                continue
            kind = "withdraw" if a == i else "wait"
        if defence.check([m], 3, True):
            return m, kind, old_gain, expected(m)


@torch.no_grad()
def consider(actor, v, old, nets, modes):
    check(v)
    if old not in v.actions or not set(modes) <= set(MODES):
        raise ValueError("invalid attack or mode")
    if not candidate(v, old):
        return {}
    position = encode(actor, v, old[1])
    if position is None:
        return {}
    x, k, p = position
    odds = predict(nets, x[None])[0]
    q = float(odds[k])
    active = [
        mode
        for mode in modes
        if (p if mode == "base" else q) >= MIN_RISK
        and (mode != "shift" or q - p >= RISE)
    ]
    if not active:
        return {}
    d = Defence(v)
    g = d.guard
    if g.wins or g.forced or g.danger or g.mates:
        return {}
    ev = Evidence(v.history, stable_sampling=True)
    raw = evidence(actor, v, ev)
    adjusted = revise(raw, odds)
    result = {}
    picks = {}
    for mode in active:
        tag = "track" if mode == "shift" else mode
        if tag not in picks:
            dist = raw if tag == "base" else adjusted
            picks[tag] = alternatives(actor, v, old, d, raw, dist, k, tag)
        if moves := picks[tag]:
            m, reason, before, after = moves
            result[mode] = Change(m, reason, Score(p, q, before, after))
    return result


def decide(actor, nets, v, state=bomb_plan.EMPTY, *, mode="track"):
    check(v)
    _, ref, _ = recall.decide(actor, v, state.defence)
    if state == bomb_plan.EMPTY and ref.kind == "base":
        pick = consider(actor, v, ref.move, nets, [mode]).get(mode)
        if pick:
            return ref, pick.move, bomb_plan.State(counter.EMPTY, True), pick
    return ref, ref.move, bomb_plan.State(ref.state, state.used), None


class CommanderPlayer(recall.RecallPlayer):
    def __init__(self, base, weights):
        super().__init__(base)
        self.models = load(weights)["track"]

    def step(self, own, side, first, events, state=bomb_plan.EMPTY):
        v = reconstruct(own, side, first, events)
        _, m, nxt, _ = decide(self.actor, self.models, v, state)
        return rotate(m, side), nxt
