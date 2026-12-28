"""Regression tests for the senior cover estimator and its search boundary."""

from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game

from junqi.envs.game import BOARD, RULES, deal, reconstruct
from junqi.models.contact import Contact
from junqi.models.cover import Cover, baseline, forecast, restore, roles
from junqi.search import cover
from junqi.search.evidence import ORIGINS, Evidence
from scripts import fit_cover


def opening():
    return deal(Random(0), "train", "advanced", "screen")


def test_labels_change_without_features_or_opponent_identity(monkeypatch):
    class Prior:
        contact = Contact().eval()

        @staticmethod
        def distribution(*args):
            return torch.full((25, 12), 1 / 12)

    monkeypatch.setattr(
        fit_cover, "actor", SimpleNamespace(search=Prior()), raising=False
    )
    board = opening()
    own = [0] * 30 + board[30:]
    v = reconstruct(own, 0, 0, [])
    assert v == reconstruct(own[::-1], 1, 1, [])
    mask = roles(v, Evidence([]), (32, 27))
    assert mask[ORIGINS.index(27)] == [1, 0]
    assert mask[ORIGINS.index(22)] == [0, 1]
    # A supporting bomb versus a non-bomb on the same hidden square.
    pairs = []
    for rank in (-10, -2):
        b = board.copy()
        for cell, piece in [(27, -3), (22, rank)]:
            source = (
                next(i for i in range(25) if b[i] == piece and i != 22)
                if b[cell] != piece
                else cell
            )
            b[cell], b[source] = b[source], b[cell]
        event = Game(b, 0).step((32, 27) if rank == -10 else (30, 25))
        r = {
            "initial": b,
            "first": 0,
            "board": BOARD,
            "rules": RULES,
            "events": [event],
        }
        pairs.append(fit_cover.examples(r)[0])
    (x, a, m), (y, b, n) = pairs
    assert (x == y).all() and (m == n).all()
    assert (a[:, 3] != b[:, 3]).any() and (a[:, 2] != b[:, 2]).any()


def test_roles_use_reachable_routes_with_camp_and_blocker():
    b = [0] * 60
    b[35], b[30], b[20] = 9, -13, -13
    ev = SimpleNamespace(at={20: ORIGINS[0], 30: ORIGINS[1]})
    v = SimpleNamespace(board=b)
    assert roles(v, ev, (35, 30))[:2] == [[0, 1], [1, 0]]
    b[25] = 2
    assert roles(v, ev, (35, 30))[0] == [0, 0]
    b[30], b[31] = 0, -13
    ev.at = {20: ORIGINS[0], 31: ORIGINS[1]}
    assert not any(t[1] for t in roles(v, ev, (35, 36)))


def test_conditional_survival_and_rank_support_are_preserved():
    q = torch.zeros(1, 25, 12)
    q[0, 0, 2] = 0.75
    q[0, 0, 9] = 0.25
    q[0, 1, 9] = 0.5
    q[0, 2, 9] = 0.5
    mask = torch.zeros(1, 25, 2)
    mask[0, 0, 0] = 1
    mask[0, 1:3, 1] = 1
    prior = baseline(q, mask, torch.tensor([9]))
    assert prior.tolist() == [[0.75, 0.75]]
    yesno = torch.tensor([[0.0, 1.0]])
    assert torch.equal(forecast(yesno, torch.tensor([[4.0, -4.0]])), yesno)
    assert fit_cover.labels([9, 10, 10], 9, mask[0, :3].tolist()) == (False, False)
    assert fit_cover.labels([2, 10, 10], 9, mask[0, :3].tolist()) == (True, True)


def test_shared_sample_keeps_only_input_worlds_and_caps_duplicates():
    b = [0] * 60
    b[35], b[30], b[25] = 9, -3, -10
    clean = b.copy()
    clean[25] = -4
    dead = b.copy()
    dead[30] = -10
    m = (35, 30)
    assert [cover.outcome(w, m) for w in (dead, clean, b)] == [0, 1, 2]
    assert not cover.condition([dead, clean], m, 0.7, 0.8)
    draws = cover.condition([b] + [dead, clean] * 31, m, 1.0, 1.0)
    assert draws.count(b) == 3
    assert all(w is b or w is dead or w is clean for w in draws)
    assert b[35] == 9 and b[30] == -3


def test_rescore_requires_material_safety_and_no_new_raid(monkeypatch):
    a, b = (35, 30), (35, 36)
    v = SimpleNamespace(board=[], quiet=0)
    monkeypatch.setattr(cover, "exposed", lambda board, m: m == a)
    for gain, risk, raid, expected in [
        (1, 1, False, None),
        (2, 1, True, None),
        (2, 1, False, b),
    ]:
        monkeypatch.setattr(
            cover,
            "counterattacks",
            lambda *args, g=gain, r=risk: [(0, 0, 0), (g, 0, r)],
        )
        monkeypatch.setattr(cover, "raids", lambda *args, flag=raid: [False, flag])
        assert cover.proposal(v, [a, b], [1], [], [1]) == expected


def test_cover_model_validation_and_build(tmp_path):
    from scripts.build_verified import build

    good = Cover().state_dict()
    assert not restore(good).training
    for bad in (
        None,
        {},
        dict(good, extra=torch.zeros(1)),
        dict(good, **{"piece.0.bias": torch.full((32,), float("nan"))}),
    ):
        with pytest.raises(ValueError):
            restore(bad)
    root = Path(__file__).parents[1]
    model = root / "junqi/web/tactic016.pt"
    if not model.exists():
        pytest.skip("optional baseline")
    for kw in [{}, {"protect_contact": True, "contact": tmp_path / "unused"}]:
        with pytest.raises(ValueError, match="unprotected 048"):
            build(model, tmp_path / "bad.pt", cover=tmp_path / "missing", **kw)


def test_real_attack_and_previous_minefield_override():
    import json
    from unittest.mock import patch

    from junqi.models.policy import load_actor
    from scripts.safe_replay import invariant
    from scripts.teach_probe import best

    d = Path(__file__).parents[1] / "experiments"
    if not all((d / n).exists() for n in ["048.pt", "049.pt"]):
        pytest.skip("optional 048 and 049 weights")
    old, new = map(load_actor, [d / "048.pt", d / "049.pt"])
    data = json.loads(Path(__file__).with_name("cover_cases.json").read_text())
    assert len(data) == 3
    for idx, case in enumerate(data):
        events = case["events"]
        v = reconstruct(
            [0] * 30 + case["own"], 0, events[0][0] if events else 0, events
        )
        before = best(v, invariant(old, v, Random(593)))
        with patch.object(cover, "reconsider", wraps=cover.reconsider) as check:
            after = best(v, invariant(new, v, Random(593)))
        if idx == 0:
            assert v.board[28] == 9 and v.board[29] == -13
            # 048 already chooses the camp on the server's CPU build.
            assert before in {(28, 29), (28, 23)} and after == (28, 23)
            assert check.call_count >= 3
        elif idx == 1:
            # A minefield re-search had already moved the commander off the rail attack.
            assert before == after == (30, 15)
            check.assert_not_called()
        else:
            assert v.board[32] == 9 and v.board[27] == -13
            assert before == (32, 27) and after == (32, 36)
            assert check.call_count >= 3


def test_free_layout_swap_uses_untouched_test_half_boards():
    from junqi.envs.game import bucket
    from scripts.safe_pairs import openings

    for i in range(3):
        a, b = Random(594601 + i), Random(594601 + i)
        boards = list(openings(a, i, False, False, free=True))
        assert boards == [deal(b, "test", "random", "random") for _ in range(8)]
        for board in boards:
            assert bucket(board[30:]) == bucket([-x for x in board[:30][::-1]]) == 9
