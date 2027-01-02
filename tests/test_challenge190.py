"""A known flag may still be displayed as an unknown piece."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game

from junqi import challenge188, challenge190
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws, public
from junqi.search import secured_attack as attack
from junqi.search.advance140 import State
from junqi.search.route_attack import Proof
from junqi.search.sampling import opening
from junqi.web.service import Service
from scripts import route_check
from scripts.secured_attack_audit import fixture


def test_public_counterplay_changes_the_continuation():
    v, old = fixture()
    assert v.board[3] == -13 and attack.known(v)
    plan = attack.start(v, old)
    assert plan.depth == 4 and plan.move(v) == (14, 9)
    assert plan.choices[((14, 9, 0), (13, 9, 3))] == (17, 13)
    assert plan.choices[((14, 9, 0), (40, 46, 0))] == (9, 4)
    assert route_check.verify(plan) == {
        "decisions": 1341,
        "replies": 1288,
        "captures": 1291,
    }
    assert attack.start(v, old, budgets=((4, 1),)) is None
    with pytest.raises(ValueError, match="unmasked"):
        attack.start(replace(v, board=(*v.board[:13], -2, *v.board[14:])), old)
    with pytest.raises(ValueError, match="illegal"):
        attack.start(v, (14, 13))


def test_no_blind_proof_and_no_plan_interruption():
    v, old = fixture()
    before = reconstruct(opening(v), 0, 0, public(v)[:30])
    assert not attack.known(before)
    assert attack.start(before, (6, 1)) is None
    for pending, post in ((State(early=True), State()), (None, State(warned=True))):
        base = SimpleNamespace(actor=None, step=lambda *_, z=post: (old, z))
        assert attack.Player(base).step(opening(v), 0, 0, public(v), pending) == (
            old,
            post,
        )


@pytest.fixture(scope="module")
def trial():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge190.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return challenge190.load()


def test_interleaved_matches_in_two_seats(trial, tmp_path, monkeypatch):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    service = Service(trials={challenge190.TAG: trial})
    assert service.catalog()["models"] == [challenge190.TAG]
    v, old = fixture()
    assert trial[1].player.base.step(opening(v), 0, 0, public(v)) == (old, State())
    games = []
    for seat, board in enumerate(draws(v, 2, 19002)):
        token = service.handle(
            {"op": "new", "model": challenge190.TAG, "first": seat, "side": 1 - seat}
        )["token"]
        match = service.matches[token]
        initial = [-x for x in board[::-1]] if seat else board
        match.initial = initial
        match.game = Game(initial, seat)
        match.setup = False
        match.memories = [Memory(private_setup(initial, p), p, seat) for p in (0, 1)]
        for e in public(v):
            match.move(rotate(e[1:3], seat))
        games.append((token, match))
    for k in range(4):
        for seat, (token, match) in enumerate(games):
            if match.game.is_terminal():
                continue
            shown = service.handle({"op": "show", "token": token, "reveal": True})
            if k == 0:
                assert tuple(shown["events"][-1][1:3]) == rotate((14, 9), seat)
                assert isinstance(match.pending, Proof)
            if not match.game.is_terminal():
                assert "opening" not in shown
                if k == 0:
                    action = rotate((13, 9) if not seat else (40, 46), seat)
                else:
                    action = match.game.get_legal_actions()[0]
                match.move(action)
    for seat, (_, match) in enumerate(games):
        assert match.game.is_terminal() and match.game.get_rewards()[seat] == 1
    assert not list(tmp_path.iterdir())


def test_volunteer_version_is_separate(trial, tmp_path, monkeypatch):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    service = Service(trials={challenge190.TAG: trial})
    assert service.catalog()["models"] == [challenge190.TAG]
    with pytest.raises(ValueError):
        service.handle({"op": "new", "model": challenge188.TAG, "side": 0, "first": 0})
    token = service.handle(
        {"op": "new", "model": challenge190.TAG, "side": 0, "first": 0}
    )["token"]
    shown = service.handle(
        {"op": "begin", "token": token, "volunteer": True, "participant": "d" * 32}
    )
    assert not shown["record_error"]
    stats = challenge190.report(trial[1])
    assert stats["model"] == challenge190.TAG
    assert stats["started"] == 1 and stats["completed"] == 0
