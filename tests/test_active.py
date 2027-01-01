"""A two-reply mobility certificate can still lead to a lost game."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from junqi._engine import keep_active

from junqi import challenge119, challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import active
from scripts import active_check as check
from scripts.active_risk import exposed
from scripts.route_check import State

ROOT = Path(__file__).parents[1]


def position():
    record = json.loads((ROOT / "tests/advance_33.json").read_text())
    own = [0] * 30 + record["own"]
    h = record["events"][:50]
    return own, h, reconstruct(own, 0, record["first"], h)


def test_threat_and_two_distinct_movers_under_every_reply():
    _, _, v = position()
    d = active.p.Defence(v)
    old, new = (30, 5), (30, 35)
    assert active.threats(v, d.guard, active.exposed(v)) == (49,)
    assert not active.exposed(replace(v, quiet=65))
    assert active.options(d, [old, new], 2, False) == [new]
    assert active.options(d, [new], 2, True) == [new]
    s = check.ck.position(v)
    assert check.certify(s, old, 2) is None
    proof = check.certify(s, new, 2)
    assert proof[2] == 118 and proof[1] > proof[2]


def test_never_pass_hidden_identity_to_search():
    _, _, v = position()
    d = active.p.Defence(v)
    board = list(v.board)
    board[44] = -1
    with pytest.raises(ValueError, match="unmasked"):
        active.exposed(replace(v, board=tuple(board)))
    with pytest.raises(ValueError, match="masked"):
        keep_active(board, d.masks, v.quiet, [(30, 35)], 2, True)


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen challenge checkpoints",
)
def test_both_seats_compatible_armies_and_expiring_plan():
    torch.set_num_threads(1)
    p = active.Player(challenge140.load()[1].player)
    own, h, v = position()
    change = active.propose(p.actor, v, (30, 5))
    assert change.move == (30, 35) and change.candidates == 11
    assert check.blind(p.actor, v, change) == {"contrast": 1, "last": 1, "runs": 4}
    expected = [
        [0, 30, 35, 0, -1, -1],
        [1, 9, 39, 0, -1, -1],
        [0, 35, 5, 0, -1, -1],
        [1, 26, 53, 0, -1, -1],
        [0, 48, 53, 3, -1, -1],
    ]
    for seat in (0, 1):
        setup = own[::-1] if seat else own
        pending = None
        for n in (0, 2, 4):
            events = h + expected[:n]
            if seat:
                events = list(map(reverse, events))
            a, pending = p.step(setup, seat, seat, events, pending)
            assert rotate(a, seat) == tuple(expected[n][1:3])
            assert pending.used
            if not n:
                with pytest.raises(ValueError, match="stale"):
                    pending.plan.validate(v)
                same, _ = p.step(setup, seat, seat, events, active.Pending(used=True))
                assert rotate(same, seat) == change.old
        assert pending.plan is None


def test_newly_exposed_piece_need_not_be_the_moving_piece():
    row = json.loads((ROOT / "tests/active_88.json").read_text())
    v = reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])
    s = check.ck.position(v)
    assert v.board[9] == 5 and v.board[15] == 8
    assert not exposed(s, (9, 13))
    assert (15, 20) not in active.p.Defence(v).guard.hangs
    assert exposed(s, (15, 20)) == {9}


def test_a_trade_does_not_count_as_an_unanswered_capture():
    b = [0] * 60
    b[30], b[31], b[32], b[41] = -13, 3, 4, 2
    s = State(b, {30: frozenset({4})}, 0)
    assert not exposed(s, (41, 42))
    s.known[30] = frozenset({4, 5})
    assert exposed(s, (41, 42)) == {31}
