"""Exercise real web sessions, commitments and separate opt-in reporting."""

from pathlib import Path

import pytest
import torch
from junqi._engine import Game

from junqi import challenge119, challenge180, challenge181
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.mine_guard import Pending
from junqi.web.service import Service
from scripts import mine_guard_audit, rail_check, route_variants

ROOT = Path(__file__).parents[1]
TAG = challenge181.TAG


def test_reject_previous_manifest(tmp_path):
    for file in challenge119.FILES:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"invalid")
    (tmp_path / "configs/challenge181.json").write_bytes(
        (ROOT / "configs/challenge180.json").read_bytes()
    )
    with pytest.raises(ValueError, match=TAG):
        challenge181.load(tmp_path)


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen challenge checkpoints",
)
def test_two_guests_interleave_mine_defences_then_separate_opt_in(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    torch.set_num_threads(1)
    trial = challenge181.load()
    service = Service(trials={TAG: trial})
    assert service.catalog()["models"] == [TAG]
    with pytest.raises(ValueError):
        service.handle({"op": "new", "model": challenge180.TAG, "side": 1, "first": 0})
    v = next(v for tag, v, _ in mine_guard_audit.fixtures() if tag == "163b-84")
    army = rail_check.sample(v, 26)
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
        assert tuple(shown["events"][-1][1:3]) == rotate((41, 46), ai)
        assert isinstance(m.pending, Pending) and m.pending.depth == 2
        assert m.pending.token is not None
        games.append((ai, token, m.pending))
    for ai, token, pending in reversed(games):
        m = service.matches[token]
        assert m.pending is pending
        shown = service.handle(
            {"op": "move", "token": token, "action": rotate((26, 51), ai)}
        )
        assert "opening" not in shown
        assert tuple(shown["events"][-1][1:3]) == rotate((46, 51), ai)
        assert isinstance(m.pending, Pending) and m.pending.depth == 1
    assert not list(tmp_path.iterdir())
    token = service.handle({"op": "new", "model": TAG, "side": 0, "first": 0})["token"]
    state = service.handle(
        {"op": "begin", "token": token, "participant": "a" * 32, "volunteer": True}
    )
    assert not state["record_error"]
    stats = challenge181.report(trial[1])
    assert stats["model"] == TAG and stats["started"] == stats["unfinished"] == 1
    assert stats["completed"] == 0
