"""Check the versioned challenge, guest mode and independent continuations."""

from pathlib import Path

import pytest
import torch
from junqi._engine import Game

from junqi import challenge119, challenge140, challenge180
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.route_attack import Proof
from junqi.web.service import Service
from scripts import breakthrough_audit, encircle_audit, route_variants

ROOT = Path(__file__).parents[1]
TAG = challenge180.TAG


def test_reject_previous_manifest(tmp_path):
    for file in challenge119.FILES:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"invalid")
    (tmp_path / "configs/challenge180.json").write_bytes(
        (ROOT / "configs/challenge140.json").read_bytes()
    )
    with pytest.raises(ValueError, match=TAG):
        challenge180.load(tmp_path)


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen challenge checkpoints",
)
def test_guests_interleave_trade_and_blockade_then_separate_opt_in(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    torch.set_num_threads(1)
    trial = challenge180.load()
    service = Service(trials={TAG: trial})
    assert service.catalog()["models"] == [TAG]
    with pytest.raises(ValueError):
        service.handle({"op": "new", "model": challenge140.TAG, "side": 1, "first": 0})
    _, v, _ = next(encircle_audit.fixtures())
    army = next(b for b, live in breakthrough_audit.formations(v) if live[23] == -1)
    games = []
    for ai in (0, 1):
        token = service.handle(
            {"op": "new", "model": TAG, "side": 1 - ai, "first": ai}
        )["token"]
        m = service.matches[token]
        initial = [-x for x in army[::-1]] if ai else army
        m.initial = initial
        m.game = Game(initial, ai)
        m.setup = False
        m.memories = [Memory(private_setup(initial, p), p, ai) for p in (0, 1)]
        for event in route_variants.public(v):
            m.move(rotate(event[1:3], ai))
        shown = service.handle({"op": "show", "token": token, "reveal": True})
        assert "opening" not in shown
        assert tuple(shown["events"][-1][1:3]) == rotate((46, 40), ai)
        assert isinstance(m.pending, Proof)
        games.append((ai, token, m.pending))
    for action in [(23, 19), (19, 6)]:
        for ai, token, pending in reversed(games):
            assert service.matches[token].pending is pending
            shown = service.handle(
                {"op": "move", "token": token, "action": rotate(action, ai)}
            )
            if action == (23, 19):
                assert "opening" not in shown
                assert tuple(shown["events"][-1][1:3]) == rotate((40, 6), ai)
            else:
                assert shown["result"] == (ai, "blocked")
    assert not list(tmp_path.iterdir())
    token = service.handle({"op": "new", "model": TAG, "side": 0, "first": 0})["token"]
    state = service.handle(
        {"op": "begin", "token": token, "participant": "a" * 32, "volunteer": True}
    )
    assert not state["record_error"]
    stats = challenge180.report(trial[1])
    assert stats["model"] == TAG and stats["started"] == stats["unfinished"] == 1
    assert stats["completed"] == 0
