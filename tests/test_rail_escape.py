"""Machine-game public prefixes, with no adversary private setup in the fixtures."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import encircle, intercept
from junqi.search import rail_escape as rail
from junqi.search.advance140 import Promise, State
from junqi.search.rescue import Defence
from scripts import cross193, route_check
from scripts.branch_audit import unchanged

FIXTURES = json.loads(Path(__file__).with_name("public194.json").read_text())


def case(i):
    b, first = list(cross193.schedule())[i - 1][2:]
    raw = FIXTURES[str(i)]
    v = reconstruct(private_setup(b, 0), 0, first, raw[:-1])
    return b, first, raw[:-1], v, tuple(raw[-1][1:3])


def covers(s, m, depth, precise):
    """Independent outcome enumeration, with or without the railway rule."""
    for _, away in route_check.advance(s, m):
        if away.quiet >= 70:
            continue
        for attack, ranks in route_check.replies(away, precise):
            if away.board[attack[1]] == 12:
                return False
            for _, home in route_check.advance(away, attack, ranks):
                legal = route_check.moves(home.board, 0)
                if not legal:
                    return False
                if (
                    depth > 1
                    and home.quiet < 70
                    and not any(
                        covers(home, reply, depth - 1, precise) for reply in legal
                    )
                ):
                    return False
    return True


@pytest.mark.parametrize(
    "i,expected", [(54, {(32, 52), (32, 53), (47, 52)}), (79, {(10, 53), (48, 53)})]
)
def test_two_certificates_and_independent_outcome_enumeration(i, expected):
    _, _, _, v, old = case(i)
    d, pool = rail.escapes(v, old)
    assert pool == expected
    assert d.check([old], 2, False) == {old}
    assert not d.check(v.actions, 2, True)
    root = route_check.State(list(v.board), d.guard.known, v.quiet)
    assert not covers(root, old, 2, True)
    for move in pool:
        assert not covers(root, move, 2, False)
        assert covers(root, move, 2, True)
        assert rail.escapes(v, move) is None
    if i == 54:
        assert rail.choose(None, d, pool) == (32, 53)


def test_reject_unmasked_illegal_and_unproven_rescue(monkeypatch):
    _, _, _, v, old = case(79)
    board = list(v.board)
    board[53] = -1
    with pytest.raises(ValueError, match="unmasked"):
        rail.escapes(replace(v, board=tuple(board)), old)
    with pytest.raises(ValueError, match="illegal"):
        rail.escapes(v, (53, 52))
    monkeypatch.setattr(intercept, "holds", lambda *args: set())
    assert rail.escapes(v, old) is None


def test_respect_live_commitments():
    b, f, h, v, old = case(79)
    party = SimpleNamespace(actor=None, step=lambda *args: (old, State()))
    p = rail.Player(party)
    args = private_setup(b, 0), 0, f, h
    for busy in (State(base=object()), State(promise=Promise(v, old)), object()):
        assert p.step(*args, busy) == (old, State())
        party.step = lambda *args, post=busy: (old, post)
        assert p.step(*args) == (old, busy)
        party.step = lambda *args: (old, State())


@pytest.fixture(scope="module")
def player():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return rail.Player(challenge191.load()[1].player)


@pytest.mark.parametrize("i,move", [(54, (32, 53)), (79, (10, 53))])
def test_hidden_substitutions_and_seat_reversal(player, i, move):
    b, f, h, v, old = case(i)
    assert player.base.step(private_setup(b, 0), 0, f, h)[0] == old
    for army in (b, *draws(v, 2, 19402)):
        for args in unchanged(v, army, f, h):
            a, post = player.step(*args)
            assert rotate(a, args[1]) == move
            assert post == rail.Cover(State(), v, move, 1)
            with pytest.raises(ValueError, match="different defence history"):
                player.step(*args, post)


def test_expiring_defence_can_be_extended(player):
    b, f, h, _, _ = case(54)
    args = private_setup(b, 0), 0, f
    m, first = player.step(*args, h)
    assert m == (32, 53)
    line = h + [[0, 32, 53, 0, -1, -1], [1, 54, 53, 1, -1, -1]]
    v = reconstruct(*args, line)
    old, _ = player.base.step(*args, line, first)
    assert old == (33, 31)
    move, next_plan = player.step(*args, line, first)
    assert move == (47, 52) and next_plan == rail.Cover(State(), v, move, 1)


def test_final_reply_uses_rail_turn_constraint(player, monkeypatch):
    """Inject a valid expiring plan on game 3, without changing its public history."""
    b, f = list(cross193.schedule())[2][2:]
    h = FIXTURES["3"]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    root = reconstruct(own, 0, f, h[:-2])
    m = tuple(h[-2][1:3])
    assert intercept.holds(Defence(root), [m], 2) == {m}
    pending = rail.Cover(State(), root, m, 1)
    d = Defence(v)
    precise = intercept.holds(d, v.actions, 1)
    legacy = d.check(v.actions, 1, True)
    assert precise - legacy == {(5, 0)}
    reply = (5, 0)

    # Control the proposal below the mine defender. Leave its actual
    # continuation, rail check and all subsequent layers in place.
    def propose(self, own, seat, first, events, pending=None):
        return rotate(reply, seat), State()

    calls = []
    holds = intercept.holds

    def record(defence, moves, depth):
        calls.append((defence.v, tuple(moves), depth))
        return holds(defence, moves, depth)

    monkeypatch.setattr(encircle.Player, "step", propose)
    monkeypatch.setattr(intercept, "holds", record)
    for army in (b, *draws(v, 4, 19488)):
        for args in unchanged(v, army, f, h):
            calls.clear()
            a, _ = player.step(*args, pending)
            assert (v, (reply,), 1) in calls
            assert rotate(a, args[1]) == reply
