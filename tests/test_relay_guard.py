"""The attacker is recognizable from a railway detour, even without a reveal."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game, extended_defence

from junqi import challenge190
from junqi.envs.game import private_setup, rotate
from junqi.models.flag_signal import draws, public
from junqi.search import mine_guard
from junqi.search import relay_guard as guard
from junqi.search.advance140 import Promise, State
from junqi.search.flank import Pledge
from junqi.search.route_attack import Proof
from junqi.search.sampling import opening
from scripts import relay_audit, route_check


def test_three_turn_forcing_line():
    v, old = relay_audit.fixture()
    d = guard.alarm(v, old)
    assert v.board[31] == -13 and guard.engineer(d, old) == 31
    assert d.guard.known[31] == {1} and d.guard.known[53] == {4, 5, 6, 7}
    assert mine_guard.holds(d, old, 2) and not mine_guard.holds(d, old, 3)
    assert mine_guard.holds(d, (21, 17), 3, 30000)
    assert not extended_defence(v.board, d.masks, v.quiet, old, 3, False, 1)
    stats = {"flag_2": 0, "flag_3": 0}
    relay_audit.loss(
        route_check.State(list(v.board), d.guard.known, v.quiet), old, stats
    )
    assert stats == {"flag_2": 63, "flag_3": 56}


def test_no_signal_without_the_public_evidence_or_budget(monkeypatch):
    v, old = relay_audit.fixture()
    with pytest.raises(ValueError, match="unmasked"):
        guard.alarm(replace(v, board=(*v.board[:31], -1, *v.board[32:])), old)
    with pytest.raises(ValueError, match="illegal"):
        guard.alarm(v, (0, 1))
    assert guard.alarm(replace(v, quiet=66), old) is None
    d = guard.alarm(v, old)
    assert guard.engineer(d, (21, 17)) is None
    d.guard.known = {**d.guard.known, 31: {1, 2}}
    assert guard.engineer(d, old) is None
    monkeypatch.setattr(guard, "extended_defence", lambda *_: False)
    assert guard.alarm(v, old) is None


def test_respect_plans_and_deadline(monkeypatch):
    v, old = relay_audit.fixture()
    active = State(base=Pledge(v, old, 5, (1,), 2), warned=True)
    actor = object()
    base = SimpleNamespace(actor=actor, step=lambda *args: (old, active))
    player = guard.Player(base)
    args = opening(v), 0, v.history[0][0], public(v)
    monkeypatch.setattr(
        guard, "neural_prior", lambda actor, view: [1] * len(view.actions)
    )
    for busy in (Proof(v, 2, {}), State(promise=Promise(v, old)), State(base=object())):
        assert player.step(*args, busy) == (old, active)
    action, post = player.step(*args, active)
    assert action != old and isinstance(post, guard.Cover)
    assert post.depth == 2 and post.base == State(warned=True)
    with pytest.raises(ValueError, match="different defence history"):
        post.validate(v)
    monkeypatch.setattr(mine_guard, "coverage_status", lambda *_: None)
    assert player.step(*args, active) == (old, active)


def test_full_policy_keeps_guard_and_replays_both_seats():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge190.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    v, old = relay_audit.fixture()
    player = guard.Player(challenge190.load()[1].player)
    prefix = public(v)
    expected = None
    for b in draws(v, 2, 19103):
        for seat in (0, 1):
            army = [-x for x in b[::-1]] if seat else b
            first = prefix[0][0] ^ seat
            own = private_setup(army, seat)
            game = Game(army, first)
            h = [game.step(rotate(e[1:3], seat)) for e in prefix]
            assert player.base.step(own, seat, first, h)[0] == rotate(old, seat)
            state = None
            for t in range(3):
                m, state = player.step(own, seat, first, h, state)
                if t == 0:
                    assert rotate(m, seat) == (21, 17)
                    assert isinstance(state, guard.Cover)
                    expected = expected or state
                    assert expected == state
                h.append(game.step(m))
                if t == 0:
                    assert rotate((31, 51), seat) not in game.get_legal_actions()
                if game.is_terminal():
                    break
                h.append(game.step(game.get_legal_actions()[0]))
                if game.is_terminal():
                    break
            assert not game.is_terminal() or game.get_rewards()[seat] >= 0


def test_shared_armies_one_action_across_worlds(monkeypatch):
    v, _ = relay_audit.fixture()
    options = [(21, 17), (50, 30)]

    def scores(actor, sims):
        assert len(sims) == 16
        for i in range(0, len(sims), 2):
            a, b = sims[i : i + 2]
            assert [s.prefix[0][1:3] for s in (a, b)] == options
            left, right = [s.game.get_global_state()[0] for s in (a, b)]
            assert [min(x, 0) for x in left] == [min(x, 0) for x in right]
        return [1, 0] * 3 + [0, 1] * 5

    monkeypatch.setattr(guard, "finish", scores)
    assert guard.compare(None, v, options) == options[1]
