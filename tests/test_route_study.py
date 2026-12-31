"""Check the player and offline challenge without model files or enemy setups."""

from dataclasses import replace

import pytest
from junqi._engine import Game
from test_terminal_finish import BLOCK, CAPTURE, HOME, OLD, PUBLIC

from junqi.envs.game import View, reconstruct
from junqi.search import route_attack as route
from scripts import route_report, route_study, route_variants


def test_keep_original_when_all_remaining_enemies_are_stationary(monkeypatch):
    # Shape from 130/97. The distance filter can prefer attacking a known mine
    # over the proposed quiet win away from the flag.
    board = [0] * 60
    board[56], board[11], board[13] = 12, 2, 3
    board[3] = -12
    board[2] = board[4] = board[8] = -13
    ranks = [0] * 60
    ranks[3] = 1 << 12
    ranks[2] = ranks[4] = ranks[8] = 1 << 11
    g = Game.position([-11 if x == -13 else x for x in board], 0)
    v = View(tuple(board), (False,) * 60, 0, tuple(g.get_legal_actions()))
    old = (11, 7)
    assert route.search(v, old, ranks).move(v) == (13, 8)
    monkeypatch.setattr(route, "masks", lambda _: ranks)
    assert route.start(v, old) is None
    g.step(old)
    assert g.is_terminal() and g.get_rewards()[0] == 1
    ranks[8] |= 1 << 10
    used = []
    route.start(v, old, usage=used)
    assert used


def test_practice_covers_legal_replies_and_keeps_only_public_events():
    v = reconstruct(HOME, 0, 0, PUBLIC)
    plan = route.start(v, OLD)
    assert route_variants.public(v) == PUBLIC
    paths = route_study.practice(plan, 0, PUBLIC)
    b = next(route_variants.draws(v, 1, 13199))
    g = Game(b, 0)
    for e in PUBLIC:
        assert g.step(tuple(e[1:3])) == e
    g.step(BLOCK)
    replies = g.get_legal_actions()
    assert len(paths) == len(replies)
    assert {tuple(p[1][1:3]) for p in paths} == set(replies)
    for path in paths:
        assert all(len(e) == 6 for e in path)
        assert tuple(path[-1][1:3]) == CAPTURE
        route_report.verify_path(HOME, 0, PUBLIC + path, plan)
    with pytest.raises(ValueError, match="prefix"):
        route_study.practice(plan, 0, PUBLIC[:-2])
    with pytest.raises(ValueError, match="deviated"):
        route_report.verify_path(
            HOME, 0, PUBLIC + paths[0], replace(plan, choices={**plan.choices, (): OLD})
        )
    with pytest.raises(ValueError, match="length"):
        route_report.verify_path(HOME, 0, PUBLIC + paths[0] + paths[0], plan)


def test_preserve_pending_when_no_attack_found():
    state, post = object(), object()
    initial = reconstruct(HOME, 0, 0, [])

    class Base:
        actor = None

        def step(self, own, seat, first, h, pending):
            assert pending is state
            return initial.actions[0], post

    player = route.Player(Base())
    assert player.step(HOME, 0, 0, [], state) == (initial.actions[0], post)
    assert player.proof is None
