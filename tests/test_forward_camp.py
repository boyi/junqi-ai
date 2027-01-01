"""A threatened rear officer, alternative hidden setups, and full-window accounting."""

import json
from dataclasses import replace

import pytest
from junqi._engine import Game
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, opening_vote
from junqi.search import forward_camp as camp
from junqi.search.reflection import action
from scripts import camp_outlook, camp_prefix, tempo_file
from scripts import forward_camp as trial
from scripts.branch_audit import unchanged

H = tempo_file.H
OLD, FRONT, BACK = tempo_file.MOVES
OWN = [0] * 30 + [
    4,
    1,
    3,
    1,
    4,
    3,
    0,
    10,
    0,
    10,
    5,
    9,
    0,
    2,
    7,
    2,
    0,
    1,
    0,
    7,
    5,
    8,
    6,
    11,
    6,
    3,
    2,
    11,
    12,
    11,
]


@pytest.fixture
def view(monkeypatch):
    monkeypatch.setattr(camp.bomb_budget, "before", lambda *_: ([2, 5, 9], 0.75))
    return reconstruct(OWN, 0, 0, H)


def test_two_bombs_both_files_both_seats_and_unknown_armies(view):
    assert view.board.count(10) == 2 and BACK in view.actions
    assert camp.alternative(None, opening_vote.mirror(view), action(OLD)) == action(
        FRONT
    )
    bot = camp.Player(fake(OLD))
    boards = [army(view, k) for k in range(6)]
    assert len({b[24] for b in boards}) > 1
    for b in boards:
        for args in unchanged(view, b, 0, H):
            assert bot.step(*args) == (rotate(FRONT, args[1]), advance140.State())


def test_needs_likely_small_target_without_flag(view, monkeypatch):
    assert camp.alternative(None, view, OLD) == FRONT
    for ranks, p in [([1, 8], 0.7499), ([1, 12], 0.99)]:
        monkeypatch.setattr(camp.bomb_budget, "before", lambda *_, r=ranks, q=p: (r, q))
        assert camp.alternative(None, view, OLD) is None


@pytest.mark.parametrize("i,r", [(19, 1), (39, 9), (44, 6), (24, 0), (38, 2)])
def test_no_threat_wrong_exchange_or_occupied_camp(view, i, r):
    b = list(view.board)
    b[i] = r
    v = replace(view, board=tuple(b))
    assert camp.alternative(None, v, OLD) is None


def test_legal_window_and_hidden_ranks(view):
    assert (
        camp.alternative(None, replace(view, history=(view.history * 3)[:16]), OLD)
        is None
    )
    assert camp.alternative(None, replace(view, actions=(FRONT,)), OLD) is None
    with pytest.raises(ValueError, match="unmasked"):
        camp.alternative(
            None, replace(view, board=view.board[:19] + (-8,) + view.board[20:]), OLD
        )


def test_no_override_of_plans_or_flag_defence(view, monkeypatch):
    base = fake(OLD)
    p = camp.Player(base)
    state = advance140.State(warned=True)
    assert p.step(OWN, 0, 0, H, state)[0] == OLD
    base.step = lambda *_: (OLD, state)
    assert p.step(OWN, 0, 0, H) == (OLD, state)

    def reject(v, old, routes, *, require_three):
        assert require_three and old == OLD and routes == [FRONT]
        return set()

    monkeypatch.setattr(camp.pursuit, "screen", reject)
    assert camp.alternative(None, view, OLD) is None


def test_scan_sees_only_the_decision_and_allows_another_move(view):
    for code in (1, 2, 3, 4):
        assert list(trial.triggers(None, OWN, 0, H + [[0, *OLD, code, -1, -1]])) == [6]
    assert not list(trial.triggers(None, OWN, 0, H + [[0, *FRONT, 0, -1, -1]]))


def replay(b, *moves):
    game = Game(b, 0)
    return [game.step(tuple(m)) for m in [*(e[1:3] for e in H), *moves]]


def test_track_exact_bomb_and_officer(view):
    b = next(b for b in (army(view, k) for k in range(100)) if b[19] in (-7, -8))
    direct = replay(b, OLD, (19, 44))
    assert trial.trace(b, 0, direct, 6, 39) == {
        "rank": 7,
        "lost": 8,
        "active": True,
        "bomb": 7,
        "trade": -b[24],
    }
    passive = replay(b, FRONT, (24, 39))
    assert trial.trace(b, 0, passive, 6, 39) == {
        "rank": 7,
        "active": False,
        "bomb": 8,
        "trade": -b[24],
    }
    assert trial.trace(b, 0, passive[:7], 6, 39) == {"rank": 7}
    with pytest.raises(ValueError, match="wrong replay"):
        trial.trace(b, 0, H + [[0, *OLD, 0, -1, -1]], 6, 39)


def test_prefix_must_include_every_eligible_turn(view, tmp_path, monkeypatch):
    b = army(view, 1)
    monkeypatch.setattr(camp_prefix.games, "jobs", lambda _: iter([("176", 1, b, 0)]))
    path = tmp_path / "short"
    path.write_text(
        json.dumps({"group": "176", "game": 1, "board": b, "first": 0, "events": H})
    )
    with pytest.raises(ValueError, match="wrong horizon"):
        list(camp_prefix.stream(path))
    path.write_text("")
    with pytest.raises(ValueError, match="shorter"):
        list(camp_prefix.stream(path))
    with pytest.raises(ValueError, match="incomplete"):
        trial.report([], True)


def test_labels_can_change_only_after_prediction(view, monkeypatch):
    def belief(search, v, ev, ranks):
        assert v == view
        return {24: {2: 0.8, 7: 0.2}, 19: {2: 0.7, 7: 0.2, 10: 0.1}}

    monkeypatch.setattr(camp_outlook.riposte, "belief", belief)
    rows = []
    for seed in range(24):
        b = army(view, seed)
        h = replay(b, OLD)
        key = ["176", seed, 0, 0]
        result = {
            "key": key,
            "changes": [(6, OLD, FRONT)],
            "old": trial.trace(b, 0, h, 6, 39),
            "new": {},
            "delta": 0.0,
        }
        r = camp_outlook.measure(None, (key, b, 0, h, None), result)
        assert (r["small"], r["threat"]) == pytest.approx((0.8, 0.3))
        assert r["actual_threat"] == (7 <= -b[19] <= 10)
        assert r["actual_small"] == (-b[24] <= 6)
        rows.append(r)
    assert {r["actual_threat"] for r in rows} == {False, True}
    assert {r["actual_small"] for r in rows} == {False, True}


def test_count_only_the_designated_bomb_even_if_the_other_trades(view):
    b = army(view, 0)
    b[35], b[37] = b[37], b[35]
    game = Game(b, 0)
    moves = [(30, 36), (16, 21), (34, 38), (12, 11), (39, 29), (22, 23), (35, 25)]
    events = [game.step(m) for m in moves]
    assert events[4][3] == events[6][3] == 3
    assert trial.trace(b, 0, events, 4, 39) == {
        "rank": 7,
        "bomb": 5,
        "active": True,
        "trade": -b[29],
    }
