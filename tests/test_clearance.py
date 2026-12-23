"""Mine clearance from the 24 public plies preceding a lost division."""

from dataclasses import replace
from random import Random

import pytest
import torch

from junqi._engine import Game
from junqi.agents.inference import probabilities
from junqi.audit_tactics import mine_losses
from junqi.envs.game import deal, private_setup, reconstruct
from junqi.models.policy import load_actor
from junqi.search.clearance import clearance_prior, opens_route
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.sampling import match
from junqi.web.service import BUNDLED


# (source, destination, outcome). Both commanders fell on the first ply.
PREFIX = (
    (32, 27, 3), (24, 23, 0), (34, 29, 2), (25, 30, 1), (35, 30, 3), (20, 21, 0),
    (40, 15, 1), (21, 15, 3), (39, 29, 3), (22, 21, 0), (45, 10, 2), (19, 44, 1),
    (49, 44, 1), (10, 50, 3), (44, 14, 1), (21, 20, 0), (14, 9, 1), (26, 50, 0),
    (33, 50, 3), (20, 50, 0), (9, 8, 1), (50, 55, 2), (8, 7, 1), (12, 11, 0),
)


def position(mirror=False, side=0, extra=()):
    own = private_setup(deal(Random(20261226), "dev", "screen", "random"), 0)

    def cell(i):
        if mirror:
            i += 4 - 2 * (i % 5)
        return 59 - i if side else i

    events = []
    for k, (i, j, outcome) in enumerate(PREFIX + extra):
        flags = [cell(56), cell(1)] if k == 0 else [-1, -1]
        if side:
            flags.reverse()
        events.append([side ^ (k % 2), cell(i), cell(j), outcome, *flags])
    setup = [own[cell(i)] for i in range(60)]
    return reconstruct(setup, side, side, events), setup, events


@pytest.mark.parametrize("mirror", [False, True])
def test_move_aside_then_clear_if_route_stays_open(mirror):
    torch.set_num_threads(1)
    v, _, _ = position(mirror)
    assert position(mirror, 1)[0] == v
    target, camp = (8, 11) if mirror else (6, 13)
    assert not any(v.board[i] == 1 and j == target for i, j in v.actions)
    if not mirror:
        old = probabilities(load_actor(BUNDLED["TACTIC-007"]), v)
        assert v.actions[old.index(max(old))] == (7, target)

    actor = load_actor(BUNDLED["TACTIC-008"])
    scores = probabilities(actor, v)
    assert v.actions[scores.index(max(scores))] == (7, camp)
    assert probabilities(actor, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(scores)
    # An illustrative response from the original game. No reply is assumed
    # while choosing the withdrawal.
    w, _, _ = position(mirror, extra=((7, 13, 0), (16, 15, 0)))
    assert sum(w.board[i] == 1 and j == target for i, j in w.actions) == 2
    after = probabilities(actor, w)
    i, j = w.actions[after.index(max(after))]
    assert w.board[i] == 1 and j == target


def test_no_hidden_identity_or_future_result_in_decision():
    torch.set_num_threads(1)
    v, own, events = position()
    actor = load_actor(BUNDLED["TACTIC-008"])
    evidence = Evidence(v.history)
    scores = probabilities(actor, v)
    for rank in (2, 11):
        # Both a platoon and a mine fit the public prefix. Only the
        # post-game counter may distinguish these two hidden worlds.
        initial = own.copy()
        for token, value in match(evidence.options | {6: [rank]}, ORIGINS).items():
            initial[token] = -value
        g = Game(initial, 0)
        observed = [g.step(tuple(h[1:3])) for h in events]
        assert observed == events
        w = reconstruct(private_setup(initial, 0), 0, 0, observed)
        assert w == v and probabilities(actor, w) == scores
        counts = mine_losses(w, (7, 6), initial[6])
        assert counts["could_clear_route"] == int(rank == 11)


def test_clearance_respects_masks_clock_and_flag_safety():
    v, _, _ = position()
    guard = Guard(v, Evidence(v.history))
    attack, camp = (7, 6), (7, 13)
    prior = [0.0] * len(v.actions)
    k, a = (v.actions.index(move) for move in (attack, camp))
    prior[k], prior[a] = 0.7, 0.3
    prediction = {j: [0.0] * 12 for j in guard.known}
    prediction[6][10] = 0.55
    assert opens_route(v.board, camp, 6)
    assert clearance_prior(v, guard, prior, {}, prediction)[a] > prior[k]
    blocked = tuple(2 if r == 1 else r for r in v.board)
    assert not opens_route(blocked, camp, 6)
    assert clearance_prior(replace(v, board=blocked), guard, prior, {}, prediction) == prior
    assert clearance_prior(v, guard, prior, {camp: 1}, prediction) == prior
    assert clearance_prior(replace(v, quiet=68), guard, prior, {}, prediction) == prior
    prediction[6][10] = 0.85
    assert clearance_prior(v, guard, prior, {attack: 0.7, camp: 0.2}, prediction)[a] > prior[a]
    prior[a] = 0
    assert clearance_prior(v, guard, prior, {}, prediction) == prior
    prior[a] = 0.3
    guard.forced = {attack}
    assert clearance_prior(v, guard, prior, {}, prediction) == prior
    guard.forced = set()
    guard.danger = {51}
    assert clearance_prior(v, guard, prior, {}, prediction) == prior
