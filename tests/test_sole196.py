"""A real avoidable one-ply blockade and a deceptive one-turn refuge."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from junqi.envs.game import private_setup, rotate
from junqi.models.flag_signal import draws
from junqi.search import blockade, intercept, last_exit
from junqi.search.advance140 import Promise, State
from junqi.search.rescue import Defence
from scripts import local196, route_check, trap196
from scripts.branch_audit import unchanged


def covered(position, m, depth):
    for _, away in route_check.advance(position, m):
        if away.quiet >= 70:
            continue
        for attack, ranks in route_check.replies(away):
            if away.board[attack[1]] == 12:
                return False
            for _, home in route_check.advance(away, attack, ranks):
                replies = route_check.moves(home.board, 0)
                if not replies:
                    return False
                if (
                    depth > 1
                    and home.quiet < 70
                    and not any(covered(home, a, depth - 1) for a in replies)
                ):
                    return False
    return True


def test_avoid_the_risky_contact_only_with_two_certified_replies():
    v, _, _, _, old = trap196.case(79)
    d = Defence(v)
    assert v.board[48] == 6 and d.guard.known[46] == {1, 2, 3, 4, 5, 6, 10}
    assert blockade.analyze(v, old) == blockade.Outlook(False, True, False)
    assert not d.check([old], 2, False)
    assert not blockade.replacements(v, old, "exact")
    safe = last_exit.options(v, old)
    assert safe == {(48, 53), (48, 54)}
    root = route_check.State(list(v.board), d.guard.known, v.quiet)
    assert not covered(root, old, 1)
    for m in safe:
        assert not d.check([m], 1, True)
        assert covered(root, m, 2)
        assert not last_exit.options(v, m)


def test_the_only_one_turn_escape_can_force_a_loss():
    v, _, _, _, old = trap196.case(54)
    d = Defence(v)
    safe = intercept.holds(d, v.actions, 1)
    assert safe == {(53, 48)}
    assert d.check(list(safe), 2, False) == safe
    assert not d.check([old], 2, False)
    assert not last_exit.options(v, old)


def test_protect_immediate_win_plans_and_mask(monkeypatch):
    v, b, f, h, old = trap196.case(79)
    exposed = list(v.board)
    exposed[46] = -6
    with pytest.raises(ValueError, match="unmasked"):
        last_exit.options(replace(v, board=tuple(exposed)), old)
    with pytest.raises(ValueError, match="illegal"):
        last_exit.options(v, (46, 52))
    busy = State(promise=Promise(v, old))
    base = SimpleNamespace(actor=None, step=lambda *args: (old, State()))
    player = last_exit.Player(base)
    args = private_setup(b, 0), 0, f, h
    assert player.step(*args, busy) == (old, State())
    base.step = lambda *args: (old, busy)
    assert player.step(*args) == (old, busy)
    monkeypatch.setattr(
        blockade, "analyze", lambda *args: blockade.Outlook(True, True, False)
    )
    assert not last_exit.options(v, old)


def test_seat_and_hidden_armies_preserve_plan(monkeypatch):
    v, b, f, h, old = trap196.case(79)
    base = SimpleNamespace(
        actor=None,
        step=lambda own, seat, *args: (rotate(old, seat), State(warned=True)),
    )
    player = last_exit.Player(base)
    monkeypatch.setattr(
        last_exit.mine_guard, "choose", lambda actor, v, pool: max(pool)
    )
    for army in (b, *draws(v, 4, 19603)):
        for args in unchanged(v, army, f, h):
            m, post = player.step(*args)
            assert rotate(m, args[1]) == (48, 54)
            assert post == last_exit.Cover(State(warned=True), v, (48, 54), 1)
            with pytest.raises(ValueError, match="different defence history"):
                post.validate(v)


@pytest.mark.parametrize("i", [11, 24])
def test_leave_bomb_only_threat_and_attack_alone(i):
    v, _, _, _, old = trap196.case(i)
    assert last_exit.options(v, old)
    assert not last_exit.local(v, old)


def test_one_retreat_budget_belongs_only_to_one_match(monkeypatch):
    v, b, f, h, old = trap196.case(79)
    assert last_exit.local(v, old) == {(48, 53), (48, 54)}
    base = SimpleNamespace(actor=None, step=lambda *args: (old, State()))
    monkeypatch.setattr(
        last_exit.mine_guard, "choose", lambda actor, v, pool: max(pool)
    )
    args = private_setup(b, 0), 0, f, h
    player = local196.Player(base)
    expected = (48, 54), last_exit.Cover(State(), v, (48, 54), 1)
    assert player.step(*args) == expected
    assert player.step(*args) == (old, State())
    assert local196.Player(base).step(*args) == expected


def test_the_exchange_is_known_only_after_the_game():
    from junqi._engine import Game, extended_defence

    from scripts import proof196

    v, b, f, h, old = trap196.case(79)
    g = Game(b, f)
    for event in h:
        assert g.step(tuple(event[1:3])) == event
    assert g.step(old) == [0, 48, 52, 0, -1, -1]
    assert g.step(proof196.REPLY[:2]) == [1, *proof196.REPLY, -1, -1]
    assert g.result()[1] == "blocked"
    d, m, cell, ranks = proof196.position(0)
    assert d.v == v and m == old and cell == 46 and ranks == {6, 10}
    result = proof196.certificate(d, cell, ranks)
    assert {j: n for (_, j), n in result.items()} == {
        42: 2,
        43: 2,
        44: 2,
        47: 1,
        49: 2,
        52: 1,
        53: 3,
        54: 3,
    }
    masks = d.masks.copy()
    masks[cell] = sum(1 << r for r in ranks)
    for move, depth in result.items():
        assert extended_defence(v.board, masks, v.quiet, move, depth, False, 100000)
    assert not proof196.certificate(d, cell, d.guard.known[cell])[old]
    assert d.guard.known[cell] == {1, 2, 3, 4, 5, 6, 10}


@pytest.mark.parametrize(
    "back,cell,size,depth", [(1, 50, 5, 2), (2, 5, 8, 3), (3, 0, 5, 4)]
)
def test_trace_the_same_exchange_partner_before_the_rail_move(back, cell, size, depth):
    from scripts import proof196

    d, old, location, ranks = proof196.position(back)
    assert location == cell and ranks == {6, 10}
    result = proof196.certificate(d, cell, ranks, depth)
    assert len(result) == size and all(result.values())
    assert result[old] == depth


@pytest.mark.parametrize(
    "ours,source,enemy,threat",
    [
        (10, 46, 2, True),  # A platoon can trade with our last bomb.
        (6, 46, 2, False),
        (6, 46, 6, True),
        (10, 46, 10, False),  # Only non-bomb attackers qualify here.
        (10, 39, 2, False),  # A railway turn requires an engineer.
        (10, 39, 1, True),
    ],
)
def test_local_gate_checks_bomb_trades_and_actual_geometry(
    monkeypatch, ours, source, enemy, threat
):
    v, _, _, _, old = trap196.case(79)
    # Isolate the final filter from the safety search and army counts.
    board = list(v.board)
    board[old[0]] = ours
    candidate = replace(v, board=tuple(board))
    safe = {(48, 53)}
    d = SimpleNamespace(
        guard=SimpleNamespace(known={source: {enemy}}), check=lambda *args: set()
    )
    monkeypatch.setattr(last_exit, "options", lambda *args: safe)
    monkeypatch.setattr(last_exit, "Defence", lambda _: d)
    assert last_exit.local(candidate, old) == (safe if threat else set())
