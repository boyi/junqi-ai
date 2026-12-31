"""Interleave actual 140 defensive plans through the shared HTTP service."""

import json
from pathlib import Path

import pytest
import torch
from junqi._engine import Game

from deploy.duel_link import linked119, linked140
from junqi import challenge119, challenge140
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import intercept, reserve
from junqi.web.service import Service
from scripts import rail_check

ROOT = Path(__file__).parents[1]
TAG = challenge140.TAG


def test_offer_keeps_the_previous_choices():
    page = (ROOT / "junqi/web/index.html").read_text()
    first = '  </style><a href="./duel.html"></a><a href="./duel-114.html"></a><button id="begin"></button>      <div id="board"></div>'
    home = linked119(first, page)
    new = linked140(home, page)
    for slug in ("duel", "duel-114", "duel-119", "duel-140"):
        assert new.count(f'href="./{slug}.html"') == 1
    for source, duel in (
        (new, page),
        (first, page),
        (home, page.replace("./140/api", "./119/api")),
    ):
        with pytest.raises(ValueError):
            linked140(source, duel)


def test_cannot_substitute_the_previous_manifest(tmp_path):
    for file in challenge119.FILES:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"invalid")
    (tmp_path / "configs/challenge140.json").write_bytes(
        (ROOT / "configs/challenge119.json").read_bytes()
    )
    with pytest.raises(ValueError, match=TAG):
        challenge140.load(tmp_path)


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen challenge checkpoints",
)
def test_public_waiting_move_retargets_all_four_games_independently(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    torch.set_num_threads(1)
    trial = challenge140.load()
    service = Service(trials={TAG: trial})
    assert service.catalog()["models"] == [TAG]
    with pytest.raises(ValueError):
        service.handle({"op": "new", "model": challenge119.TAG, "side": 1, "first": 0})
    data = json.loads((ROOT / "tests/intercept_21.json").read_text())
    h = data["events"][:78]
    line = h + [[0, 10, 15, 0, -1, -1], [1, 53, 58, 1, -1, -1]]
    v = reconstruct([0] * 30 + data["own"], 0, 0, line)
    games = []
    for rank in (1, 2):
        b = rail_check.sample(v, 13, rank)
        for ai in (0, 1):
            initial = [-x for x in reversed(b)] if ai else b
            token = service.handle(
                {"op": "new", "model": TAG, "side": 1 - ai, "first": ai}
            )["token"]
            m = service.matches[token]
            m.setup = False
            m.initial = initial
            m.game = Game(initial, ai)
            m.memories = [Memory(private_setup(initial, p), p, ai) for p in (0, 1)]
            for e in h:
                m.move(rotate(e[1:3], ai))
            shown = service.handle({"op": "show", "token": token})
            assert tuple(shown["events"][-1][1:3]) == rotate((10, 15), ai)
            assert not m.pending.early and isinstance(
                m.pending.promise.plan, intercept.Plan
            )
            games.append((ai, token, m, m.pending))
    for ai, token, m, state in reversed(games):
        assert state == m.pending
        req = {
            "op": "move",
            "token": token,
            "action": rotate((53, 58), ai),
            "reveal": True,
        }
        shown = service.handle(req)
        assert tuple(shown["events"][-1][1:3]) == rotate((15, 40), ai)
        assert m.pending.early and isinstance(m.pending.promise.plan, reserve.Plan)
        assert m.pending.promise.root == v
        assert "opening" not in shown and all(
            x >= 0 or x in (-12, -13) for x in shown["cells"]
        )
        assert service.handle({"op": "show", "token": token}) == shown
        with pytest.raises(ValueError, match="different defence history"):
            state.promise.depth(state.promise.root)
    assert not list(tmp_path.iterdir())


def test_overridden_continuation_drops_the_old_attack_in_both_players(monkeypatch):
    from junqi.search.advance140 import AdvancePlayer, Promise, State
    from scripts import intercept_eval as offline

    data = json.loads((ROOT / "tests/intercept_21.json").read_text())
    own = [0] * 30 + data["own"]
    h = data["events"]
    root = reconstruct(own, 0, 0, h[:2])
    previous = tuple(h[2][1:3])
    kept = tuple(h[4][1:3])
    played = tuple(h[6][1:3])
    v = reconstruct(own, 0, 0, h[:6])
    refused = next(m for m in v.actions if m != played)
    plan = intercept.Plan(root, previous, previous, (), True)
    attack = object()

    class Base:
        actor = None

        def step(self, own, side, first, events, pending):
            if len(events) == 4:
                assert pending is None
                return kept, attack
            if len(events) == 6:
                assert pending is attack
                return refused, object()
            assert len(events) == 8 and pending is None
            return tuple(h[8][1:3]), None

    monkeypatch.setattr(
        intercept, "finish", lambda actor, v, m, depth: kept if depth == 2 else played
    )
    monkeypatch.setattr(intercept, "propose", lambda *a, **k: None)
    monkeypatch.setattr(intercept, "escape", lambda *a: None)
    monkeypatch.setattr(offline.pe, "controller", lambda _: Base())
    web = AdvancePlayer(Base())
    trial = offline.Player("escape")
    trial.pending = (root, previous, plan)
    state = State(None, Promise(root, previous, plan), True)
    pending = None
    for t in (4, 6, 8):
        a, state = web.step(own, 0, 0, h[:t], state)
        b, pending = trial.step(own, 0, 0, h[:t], pending)
        assert a == b == tuple(h[t][1:3])
        assert state.base is pending
        if t == 4:
            assert pending is attack and state.promise is not None
        else:
            assert pending is None and state.promise is None
