"""Audit the entire attack tree and its execution from a private prefix."""

from dataclasses import replace
from random import Random

import pytest
from junqi._engine import Game, route_plan
from test_terminal_finish import BLOCK, CAPTURE, HOME, OLD, PUBLIC

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import route_attack as route
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts import route_check


def test_same_rank_must_turn_and_win_the_exchange():
    v = reconstruct(HOME, 0, 0, PUBLIC)
    loose = route.start(v, OLD, precise=False)
    tight = route.start(v, OLD)
    assert loose.depth == 3 and loose.move(v) == OLD
    assert tight.depth == 2 and tight.move(v) == BLOCK
    assert route_check.verify(tight)["replies"] == 34
    assert route_check.verify(loose, precise=False)["captures"] == 42
    # B1 to B4 around the officer at B3 can only be an engineer.
    assert tight.choices[((13, 8, 0), (5, 8, 2))] == CAPTURE
    assert ((13, 8, 0), (5, 8, 3)) not in tight.choices
    with pytest.raises(ValueError, match="missing"):
        route_check.verify(tight, precise=False)


def test_exhaustion_and_missing_or_spurious_replies_are_rejected():
    v = reconstruct(HOME, 0, 0, PUBLIC)
    plan = route.start(v, OLD)
    tree, used = route_plan(v.board, route.masks(v), v.quiet, 2, OLD, 4500, True)
    assert {tuple(p): m for p, m in tree} == plan.choices
    for n in (0, 1, used - 1):
        assert not route_plan(v.board, route.masks(v), v.quiet, 2, OLD, n, True)[0]
    missing = plan.choices.copy()
    missing.popitem()
    with pytest.raises(ValueError, match="missing"):
        route_check.verify(replace(plan, choices=missing))
    bad = plan.choices | {((1, 1, 0),): OLD}
    with pytest.raises(ValueError, match="unreachable"):
        route_check.verify(replace(plan, choices=bad))
    with pytest.raises(ValueError, match="missing"):
        route_check.verify(replace(plan, depth=1))
    with pytest.raises(ValueError, match="stale"):
        plan.move(reconstruct(HOME, 0, 0, PUBLIC[:-2]))
    with pytest.raises(ValueError, match="unmasked"):
        route.start(replace(v, board=(*v.board[:5], -10, *v.board[6:])), OLD)
    with pytest.raises(ValueError, match="illegal"):
        route.start(v, (7, 7))


def test_both_headquarters_require_a_single_first_move_and_a_public_follow_up():
    board = [0] * 60
    masks = [0] * 60
    board[56] = 12
    board[6], board[8] = 1, 7
    board[1] = board[3] = board[27] = -13
    masks[1] = masks[3] = (1 << 12) | (1 << 11)
    masks[27] = 1 << 3
    a = (6, 1)
    assert not route_plan(board, masks, 0, 1, a, 500, True)[0]
    tree, _ = route_plan(board, masks, 0, 2, a, 500, True)
    choices = {tuple(p): m for p, m in tree}
    assert choices[()] == a
    for flag in (1, 3):
        b = board.copy()
        b[27] = -3
        b[1] = b[3] = -11
        b[flag] = -12
        game = Game.position(b, 0)
        event = game.step(a)
        if flag == 1:
            assert game.is_terminal() and game.get_rewards()[0] == 1
            continue
        assert not game.is_terminal()
        for m in game.get_legal_actions():
            g = Game.position(b, 0)
            assert g.step(a) == event
            reply = g.step(m)
            take = choices[tuple(tuple(e[1:4]) for e in (event, reply))]
            assert take == (8, 3)
            g.step(take)
            assert g.is_terminal() and g.get_rewards()[0] == 1
    # An enemy who can immediately take our own flag must refute the plan.
    board[51] = -13
    masks[51] = 1 << 2
    assert not route_plan(board, masks, 0, 2, a, 500, True)[0]


def test_clock_and_board_validation():
    v = reconstruct(HOME, 0, 0, PUBLIC)
    ranks = route.masks(v)
    assert not route_plan(v.board, ranks, 68, 2, OLD, 4500, True)[0]
    for depth, n in ((0, 1), (6, 5), (2, 100001)):
        with pytest.raises(ValueError):
            route_plan(v.board, ranks, 0, depth, OLD, n, True)
    with pytest.raises(ValueError, match="illegal"):
        route_plan(v.board, ranks, 0, 2, (3, 3), 100, True)
    with pytest.raises(ValueError, match="masked"):
        route_plan([*v.board[:5], -1, *v.board[6:]], ranks, 0, 2, OLD, 100, True)


@pytest.mark.parametrize("rank", [1, 8, 10])
def test_continuations_are_shared_across_hidden_armies_and_both_seats(rank):
    v = reconstruct(HOME, 0, 0, PUBLIC)
    b = opening(v)
    e = Evidence(v.history, stable_sampling=True)
    s = Sampler(e, [[1] * 12] * 25)
    for token, r in s.draw(Random(13099), fixed={e.at[5]: rank}).items():
        b[token] = -r
    sim = Simulation(b, v.history)
    assert sim.decision() == v
    sim.move(BLOCK)
    replies = sim.decision().actions

    class Base:
        actor = None

        def step(self, own, side, first, h, state):
            assert len(h) == 60
            return rotate(OLD, side), None

    for side in (0, 1):
        player = route.Player(Base())
        own = HOME[::-1] if side else HOME
        h = list(map(reverse, PUBLIC)) if side else PUBLIC
        m, plan = player.step(own, side, side, h)
        assert rotate(m, side) == BLOCK
        for reply in replies:
            line = Simulation(b, v.history)
            line.move(BLOCK)
            line.move(reply)
            suffix = list(map(reverse, line.prefix)) if side else list(line.prefix)
            m, post = player.step(own, side, side, h + suffix, plan)
            assert rotate(m, side) == CAPTURE and post is plan
            line.move(CAPTURE)
            assert line.game.is_terminal() and line.game.get_rewards()[0] == 1
