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


def test_exit_depends_on_public_risk_not_the_identity_on_b4():
    from scripts.advance_losses import inspect

    record = json.loads((ROOT / "tests/advance_33.json").read_text())
    own = [0] * 30 + record["own"]
    first, h = record["first"], record["events"]
    kind, move, exposure, safe = inspect(own, first, h)
    assert kind == "safe_alternative" and move == (11, 6)
    assert exposure.can_lose and not exposure.always_exposed and not exposure.can_win
    assert set(safe) == {(11, 10), (11, 15), (11, 16), (11, 17)}
    v = reconstruct(own, 0, first, h[:-2])
    for rank in (7, 11):
        b = rail_check.sample(v, 8, rank)
        for seat in (0, 1):
            initial = [-x for x in reversed(b)] if seat else b
            g = Game(initial, first ^ seat)
            events = [g.step(rotate(e[1:3], seat)) for e in h[:-2]]
            assert (
                reconstruct(private_setup(initial, seat), seat, first ^ seat, events)
                == v
            )
            g.step(rotate(move, seat))
            reply = rotate((8, 6), seat)
            assert (reply in g.get_legal_actions()) == (rank == 7)
            if rank == 7:
                g.step(reply)
                assert g.result() == (1 - seat, "blocked")
