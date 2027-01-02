"""Act through the real service using only a recorded friendly opening and public moves."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game

from junqi import challenge184, challenge188
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models import flag_signal
from junqi.search import flag_tempo as tempo
from junqi.search.advance140 import State
from junqi.search.tree import Simulation
from junqi.web.service import Service

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads(Path(__file__).with_name("flag_signal_probe.json").read_text())
CASE = next(c for c in CASES if c["key"][1] == "175")
FIRST = CASE["key"][3]


def position():
    return reconstruct(CASE["own"], 0, FIRST, CASE["history"])


@pytest.fixture(scope="module")
def trial():
    if not all((ROOT / f).is_file() for f in challenge188.FILES):
        pytest.skip("needs frozen weights")
    torch.set_num_threads(1)
    return challenge188.load()


@pytest.mark.parametrize("changed", challenge188.EXTRA)
def test_manifest_includes_both_forecasts(tmp_path, changed):
    from hashlib import sha256

    manifest = {"model": challenge188.TAG, "retry": False, "sha256": {}}
    for name in challenge188.FILES:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"weights")
        manifest["sha256"][name] = sha256(b"weights").hexdigest()
    (tmp_path / "configs/challenge188.json").write_text(json.dumps(manifest))
    (tmp_path / changed).write_bytes(b"replacement")
    with pytest.raises(ValueError, match="unexpected TACTIC-188"):
        challenge188.load(tmp_path)


def test_consensus_requires_both_models():
    assert tempo.Forecast((8, 3), 0.9, 0.6).agree
    assert not tempo.Forecast((8, 3), 0.99, 0.5).agree
    assert not tempo.Forecast((8, 3), 0.49, 0.99).agree


def test_never_change_a_pending_plan_or_a_committed_continuation():
    for before, post in ((object(), State()), (None, State(warned=True))):
        base = SimpleNamespace(actor=None, step=lambda *_, state=post: ((8, 6), state))
        player = tempo.Player(base, None)
        assert player.step(None, 0, 0, None, before) == ((8, 6), post)


def test_earlier_opportunity_not_reopened():
    v = position()
    assert tempo.first(v)
    b = next(flag_signal.draws(v, 1, 18801))
    s = Simulation(b, v.history)
    s.move((8, 6))
    reply = s.decision()
    s.move(
        next(
            m for m in reply.actions if reply.board[m[1]] == 0 and m[1] not in (51, 53)
        )
    )
    assert not tempo.first(s.decision())


def test_two_seats_and_opposite_flags(trial, monkeypatch, tmp_path):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    service = Service(trials={challenge188.TAG: trial})
    assert service.catalog()["models"] == [challenge188.TAG]
    v = position()
    pred = tempo.forecast(trial[1].player.actor, tempo.load(ROOT), v, (8, 6))
    assert pred.agree and pred.move == (8, 3)
    assert trial[1].player.base.step(CASE["own"], 0, FIRST, CASE["history"])[0] == (
        8,
        6,
    )
    b = next(flag_signal.draws(v, 1, 18802))
    for board in (b, flag_signal.swap(b)):
        for seat in (0, 1):
            f = FIRST ^ seat
            token = service.handle(
                {"op": "new", "model": challenge188.TAG, "side": 1 - seat, "first": f}
            )["token"]
            m = service.matches[token]
            initial = [-x for x in board[::-1]] if seat else board
            m.initial = initial
            m.game = Game(initial, f)
            m.setup = False
            m.memories = [Memory(private_setup(initial, p), p, f) for p in (0, 1)]
            for e in CASE["history"]:
                m.move(rotate(e[1:3], seat))
            shown = service.handle({"op": "show", "token": token, "reveal": True})
            assert tuple(shown["events"][-1][1:3]) == rotate((8, 3), seat)
            assert (shown["events"][-1][3] == 4) == (board[3] == -12)
            if not m.game.is_terminal():
                assert "opening" not in shown
    assert not list(tmp_path.iterdir())


def test_isolated_enrollment(trial, monkeypatch, tmp_path):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    service = Service(trials={challenge188.TAG: trial})
    assert service.catalog()["models"] == [challenge188.TAG]
    with pytest.raises(ValueError):
        service.handle({"op": "new", "model": challenge184.TAG, "side": 0, "first": 0})
    token = service.handle(
        {"op": "new", "model": challenge188.TAG, "side": 0, "first": 0}
    )["token"]
    shown = service.handle(
        {"op": "begin", "token": token, "volunteer": True, "participant": "c" * 32}
    )
    assert not shown["record_error"]
    stats = challenge188.report(trial[1])
    assert stats["model"] == challenge188.TAG
    assert stats["started"] == stats["unfinished"] == 1
    assert stats["completed"] == 0
