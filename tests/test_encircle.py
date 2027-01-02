"""A recapture can remove the last defender, yet we must move once more."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from junqi._engine import Game, encircle_plan, route_plan

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, encircle
from junqi.search import route_attack as route
from junqi.search.sampling import opening
from scripts import (
    breakthrough_audit,
    encircle_audit,
    encircle_scan,
    route_check,
    route_variants,
)
from scripts.branch_audit import unchanged

CASES = list(encircle_audit.fixtures())
_, V, OLD = CASES[0]
ROOT = (46, 40)
H = route_variants.public(V)
OWN = opening(V)


def test_a_railway_attack_also_wins_when_the_engineers_trade():
    ranks = route.masks(V)
    assert route_plan(V.board, ranks, V.quiet, 3, OLD, 6000, True)[0] == []
    proof = encircle.start(V, OLD)
    assert proof.depth == 3
    assert proof.choices[()] == ROOT
    assert route_check.verify(proof) == {
        "decisions": 183,
        "captures": 169,
        "blockades": 5,
        "replies": 182,
    }
    assert encircle_audit.verify(V, OLD, proof) == (
        11,
        8,
        183,
        {(5, "blocked"): 5, (5, "flag"): 759},
    )
    path = ((46, 40, 0), (23, 19, 0), (40, 6, 1), (19, 6, 3))
    # A legal move far from A2 completes the win.
    assert proof.choices[path][1] != 1
    missing = proof.choices.copy()
    del missing[path]
    with pytest.raises(ValueError, match="missing"):
        route_check.verify(replace(proof, choices=missing))


@pytest.mark.parametrize("index,armies,leaves", [(1, 1, 41), (2, 10, 380)])
def test_existing_conversions_remain_proven(index, armies, leaves):
    _, v, old = CASES[index]
    proof = encircle.start(v, old)
    assert proof and route_check.verify(proof)
    count, _, _, outcomes = encircle_audit.verify(v, old, proof)
    assert count == armies and sum(outcomes.values()) == leaves


def test_resource_limit_and_clock():
    ranks = route.masks(V)
    plan, spent = encircle_plan(V.board, ranks, V.quiet, 3, OLD, 6000)
    assert plan and spent > 1
    for n in (0, 1, spent - 1):
        assert not encircle_plan(V.board, ranks, V.quiet, 3, OLD, n)[0]
    assert not encircle.start(V, OLD, budgets=((3, spent - 1),))
    assert not encircle.start(replace(V, quiet=69), OLD)
    for depth, limit in ((0, 10), (6, 1000), (3, 100001)):
        with pytest.raises(ValueError):
            encircle_plan(V.board, ranks, V.quiet, depth, OLD, limit)
    with pytest.raises(ValueError):
        encircle_plan(V.board, ranks, V.quiet, 3, (46, 6), 100)
    with pytest.raises(ValueError):
        encircle.start(V, (46, 6))
    b = list(V.board)
    b[23] = -1
    with pytest.raises(ValueError, match="unmasked"):
        encircle.start(replace(V, board=tuple(b)), OLD)
    with pytest.raises(ValueError):
        encircle_plan(b, ranks, V.quiet, 3, OLD, 6000)


def test_commitment_on_each_seat_then_abort_a_stale_replay(monkeypatch):
    calls = []

    def step(own, s, f, h, pending):
        calls.append(pending)
        return rotate(OLD, s), advance140.State()

    player = encircle.Player(SimpleNamespace(step=step))
    proof = encircle.start(V, OLD)
    for b, _ in breakthrough_audit.formations(V):
        for args in unchanged(V, b, 0, H):
            action, plan = player.step(*args)
            assert rotate(action, args[1]) == ROOT and plan == proof
    assert len(calls) == 22
    b = next(b for b, live in breakthrough_audit.formations(V) if live[23] == -1)
    env = Game(b, 0)
    h = H.copy()
    for e in H:
        assert env.step(tuple(e[1:3])) == e
    for action in (ROOT, (23, 19), (40, 6), (19, 6)):
        h.append(env.step(action))
    assert not env.is_terminal()
    for args in unchanged(reconstruct(OWN, 0, 0, h), b, 0, h):
        action, post = player.step(*args, proof)
        assert post == proof
        assert (
            rotate(action, args[1])
            == proof.choices[tuple(tuple(e[1:4]) for e in h[-4:])]
        )
    assert len(calls) == 22
    with pytest.raises(ValueError, match="stale"):
        player.step(OWN, 0, 0, [], proof)
    monkeypatch.setattr(encircle, "start", lambda *args: None)
    token = advance140.State(warned=True)
    assert player.step(OWN, 0, 0, H, token) == (OLD, advance140.State())
    assert calls[-1] == token


def test_prescreen_does_not_miss_the_first_commitment():
    hit = encircle_scan.first_plan(OWN, 0, H + [[0, *OLD, 0, -1, -1]])
    assert hit == (len(H), encircle.start(V, OLD))
    assert not encircle.eligible([-13] * 8 + [0] * 52, [False] * 60)
    two = list(V.board)
    two[6] = 0
    two[16] = -13
    assert not encircle.eligible(two, V.moved)
    assert not encircle.start(
        reconstruct(OWN, 0, 0, []), reconstruct(OWN, 0, 0, []).actions[0]
    )


def test_blockade_precedes_clock_but_needs_a_move():
    board, bits = [0] * 60, [0] * 60
    board[1], board[56], board[44] = -12, 12, 2
    bits[1] = 1 << 12
    # Even a non-capture reaching quiet 70 wins when the next side is stuck.
    plan, _ = encircle_plan(board, bits, 69, 1, (44, 39), 100)
    assert len(plan) == 1 and plan[0][0] == []
    # In the regression position remove our reserves. After the opponent
    # trades engineers we are now the first player who cannot move.
    board = list(V.board)
    for i in (13, 21, 59):
        board[i] = 0
    plan, spent = encircle_plan(board, route.masks(V), V.quiet, 3, ROOT, 6000)
    assert not plan and spent < 6000
    live = next(live for _, live in breakthrough_audit.formations(V) if live[23] == -1)
    game = Game.position([x if x >= 0 else live[i] for i, x in enumerate(board)], 0)
    for m in (ROOT, (23, 19), (40, 6), (19, 6)):
        game.step(m)
    assert game.result() == (1, "blocked")
