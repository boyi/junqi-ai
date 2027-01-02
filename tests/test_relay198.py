"""Recheck the masked relay, its follow-up and the other losing endings."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game, extended_defence, moves

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import (
    engineer_watch,
    gate_trade,
    intercept,
    mine_guard,
    rail_escape,
    rear_entry,
    relay_guard,
    relay_pair,
)
from junqi.search.advance140 import Promise, State
from junqi.search.guard import after
from junqi.search.rescue import Defence
from scripts import audit198, forks198, route_check, twins198
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.twins198 import example


@pytest.fixture(scope="module")
def base():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return player()


def test_only_the_pair_is_sufficient():
    v, _, _, _, old = example(60)
    d = Defence(v)
    assert d.guard.known[28] == set(range(1, 10))
    assert d.guard.known[46] == set(range(4, 10))
    assert relay_guard.engineer(d, old) is None
    b = after(list(v.board), *old)
    assert gate_trade.routes(b, 51) - gate_trade.routes(v.board, 51) == {28}
    assert (46, 6) in set(relay_pair.pairs(b, 28, 51))
    masks = d.masks.copy()
    masks[28] = 2
    assert not extended_defence(v.board, masks, v.quiet, old, 3, False, 100000)
    for rank in range(4, 10):
        masks[46] = 1 << rank
        assert bool(
            extended_defence(v.board, masks, v.quiet, old, 3, False, 100000)
        ) == (rank >= 6)
    assert mine_guard.holds(d, old, 2)
    assert not mine_guard.holds(d, old, 3, 30000)
    assert mine_guard.holds(d, (34, 10), 3, 30000)


def test_immediate_recaptures_without_the_defence_solver():
    v, _, _, _, old = example(60)
    known = {**Defence(v).guard.known, 28: {1}, 46: {6, 7, 8, 9}}
    s = route_check.State(after(list(v.board), *old), known, v.quiet + 1)
    assert dict(route_check.replies(s))[28, 51] == {1}
    ((event, q),) = route_check.advance(s, (28, 51), {1})
    assert event == (28, 51, 1)
    # No friendly counter-win before the engineer can take the flag.
    assert not any(12 in q.known.get(j, ()) for _, j in moves(q.board, 0))
    counters = [m for m in moves(q.board, 0) if m[1] == 51]
    assert set(counters) == {(34, 51), (52, 51)}
    for m in counters:
        ((_, r),) = route_check.advance(q, m)
        attackers = dict(route_check.replies(r))[46, 51]
        assert attackers == known[46]
        ((result, z),) = route_check.advance(r, (46, 51), attackers)
        # If our engineer trades, J2 enters an empty square. Otherwise J2 captures.
        assert result == (46, 51, int(m[0] == 52))
        for final in moves(z.board, 0):
            assert 12 not in z.known.get(final[1], ())
            if final[1] == 51:
                assert all(a[2] == 2 for a, _ in route_check.advance(z, final))
        assert (51, 56) in dict(route_check.replies(z))


def test_require_overlap_and_reject_unmasked_input(monkeypatch):
    v, _, _, _, old = example(60)
    actor = SimpleNamespace(search=None)
    rows = {28: {1: 0.8, 2: 0.2}, 46: {4: 0.2, 6: 0.2, 7: 0.2, 8: 0.2, 9: 0.2}}
    monkeypatch.setattr(relay_pair, "belief", lambda *args: rows)
    assert not list(relay_pair.risks(v, old, actor))
    rows[28] = {1: 1.0}
    ((d, risk),) = relay_pair.risks(v, old, actor)
    assert risk.ranks == (6, 7, 8, 9) and risk.support == pytest.approx(0.8)
    assert d.masks == Defence(v).masks
    board = list(v.board)
    board[28] = -1
    leaked = replace(v, board=tuple(board))
    with pytest.raises(ValueError, match="unmasked"):
        relay_pair.proposal(actor, leaked, old)
    with pytest.raises(ValueError, match="unmasked"):
        rear_entry.options(leaked, old)


@pytest.mark.parametrize(
    "number,move,source,partner,ranks",
    [(60, (34, 10), 28, 46, (6, 7, 8, 9)), (30, (23, 17), 26, 52, (8, 9))],
)
def test_policy_and_plans(base, number, move, source, partner, ranks):
    v, b, f, h, old = example(number)
    p = relay_pair.Player(base)
    new, risk = relay_pair.proposal(base.actor, v, old)
    assert (new, risk.engineer, risk.partner, risk.ranks) == (
        move,
        source,
        partner,
        ranks,
    )
    assert 0.75 <= risk.support <= 1
    expected = None
    for args in unchanged(v, b, f, h):
        a, z = base.step(*args)
        assert rotate(a, args[1]) == old
        m, post = p.step(*args)
        assert rotate(m, args[1]) == move
        assert post == relay_pair.Cover(z, v, move, 2)
        if expected is not None:
            assert expected == post
        expected = post
    active = State(promise=Promise(v, old))
    args = private_setup(b, 0), 0, f, h
    for pending, post in ((active, State()), (None, active), (expected, State())):
        fake = SimpleNamespace(actor=None, step=lambda *args, post=post: (old, post))
        for cls in (relay_pair.Player, rear_entry.Player):
            assert cls(fake).step(*args, pending) == (old, post)


def test_follow_both_replies(base):
    _, b, f, h, _ = example(60)
    game = Game(b, f)
    for e in h:
        assert game.step(tuple(e[1:3])) == e
    own = private_setup(b, 0)
    p = relay_pair.Player(base)
    state = None
    for depth, (move, reply) in enumerate(
        [((34, 10), (5, 10)), ((39, 29), (28, 50)), ((50, 15), None)]
    ):
        m, state = p.step(own, 0, f, h, state)
        assert m == move
        if depth < 2:
            assert isinstance(state, mine_guard.Pending)
            assert state.depth == 2 - depth
            assert state.root == reconstruct(own, 0, f, h)
            h.extend([game.step(m), game.step(reply)])
        else:
            assert not isinstance(state, mine_guard.Pending)


def test_twins_preserve_all_visible_events_and_private_inputs():
    seen = set()
    v, b, f, h, old = example(60)
    for (i, eng, high), army, first, line, m in twins198.jobs():
        assert (first, line, m) == (f, h, old)
        assert army[30:] == b[30:]
        assert (army[28] == -1) == eng
        assert (army[10] <= -6) == high
        assert reconstruct(private_setup(army, 0), 0, f, h) == v
        seen.add((i, eng, high))
    assert len(seen) == 32


def test_distinguish_two_and_three_turn_losses():
    v, _, _, _, old = example(49)
    d, safe = rear_entry.options(v, old)
    assert safe == {(46, 45)}
    assert not rail_escape.escapes(v, old)
    assert intercept.holds(d, safe, 3) == safe
    assert not rear_entry.options(v, (46, 45))
    with pytest.raises(ValueError, match="illegal"):
        rear_entry.options(v, (17, 17))
    v, _, _, _, old = example(67)
    assert rail_escape.escapes(v, old)[1] == {(47, 52)}
    assert not rear_entry.options(v, old)


def test_delaying_the_trade_is_vetoed(base):
    v, b, f, h, old = example(64)
    for args in unchanged(v, b, f, h):
        p = engineer_watch.Player(base)
        m, s = p.step(*args)
        assert (m, s) == base.step(*args)
        assert rotate(m, args[1]) == old
        assert (p.trial[2].move, p.trial[-1]) == ((31, 25), False)


def test_blocked_loss_and_bad_diagnostics(tmp_path):
    v, b, f, h, old = example(9)
    assert intercept.holds(Defence(v), v.actions, 1) == {(11, 6), (11, 10), (11, 17)}
    game = Game(b, f)
    for e in h:
        assert game.step(tuple(e[1:3])) == e
    line = h + [game.step(old), game.step((0, 5))]
    row = {"board": b, "first": f, "events": line, "score": 0.0, "branches": []}
    end, positions = audit198.review(row)
    assert end == "blocked" and positions[0][2] == old
    audit198.verify_branches(row)
    with pytest.raises(ValueError):
        audit198.verify_branches(dict(row, branches=[{}]))
    with pytest.raises(ValueError, match="invalid score"):
        audit198.review(dict(row, score=0.5))
    path = tmp_path / "missing"
    path.write_text("")
    with pytest.raises(ValueError, match="missing game"):
        forks198.position(path, 1, 1)


def test_forced_diagnostic_is_separate_from_the_proposal(base):
    v, b, f, h, old = example(60)
    key = (0, True, True)
    assert relay_pair.proposal(base.actor, v, old)[0] == (34, 10)
    row = twins198.decoy((key, b, f, h, old))
    assert row["taken"] and row["move"] == (34, 40) and row["depth"] == 3
    assert (row["ply"], row["end"], row["score"]) == (61, "flag", 1.0)
    assert row["tail"][:2] == [[0, 34, 40, 0, -1, -1], [1, 46, 40, 1, -1, -1]]
    # From the other seat the railway turn reveals an engineer unambiguously.
    other, first, line = games.orient(b, f, h + row["tail"][:1], 1)
    rv = reconstruct(private_setup(other, 0), 0, first, line)
    assert Defence(rv).guard.known[59 - 40] == {1}
    assert (59 - 46, 59 - 40) in rv.actions
