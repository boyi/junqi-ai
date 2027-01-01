"""Masked railway decisions, plan precedence and referee-only accounting."""

from dataclasses import replace

import pytest
from junqi._engine import Game
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, opening_vote
from junqi.search import rail_retreat as rail
from junqi.search.reflection import action
from scripts import rail_case, rail_retreat
from scripts.branch_audit import unchanged

H, OWN = rail_case.H, rail_case.OWN
OLD, NEW = rail_case.MOVES


def position():
    return reconstruct(OWN, 0, 0, H)


def test_both_seats_and_files_with_unknown_enemy_army():
    v = position()
    assert rail.alternative(opening_vote.mirror(v), action(OLD)) == action(NEW)
    bot = rail.Player(fake(OLD))
    boards = [army(v, seed) for seed in range(4)]
    assert len({b[19] for b in boards}) > 1
    for b in boards:
        for args in unchanged(v, b, 0, H):
            assert bot.step(*args) == (rotate(NEW, args[1]), advance140.State())


@pytest.mark.parametrize("i,r", [(19, 5), (29, 1), (49, 6), (38, 10), (39, 0), (44, 7)])
def test_needs_a_clear_file_last_bomb_and_heavy_rear(i, r):
    v = position()
    b = list(v.board)
    b[i] = r
    assert rail.alternative(replace(v, board=tuple(b)), OLD) is None


def test_only_quiet_arrival_and_within_budget():
    v = position()
    e = v.history[-1]
    for h in (v.history * 4, v.history[:-1] + (e[:3] + (1,) + e[4:],), v.history[:-2]):
        assert rail.alternative(replace(v, history=h), OLD) is None
    assert rail.alternative(v, NEW) is None
    with pytest.raises(ValueError, match="unmasked"):
        rail.alternative(replace(v, board=v.board[:19] + (-8,) + v.board[20:]), OLD)


def test_respect_both_incoming_and_new_plans_and_defence(monkeypatch):
    base = fake(OLD)
    p = rail.Player(base)
    state = advance140.State(warned=True)
    assert p.step(OWN, 0, 0, H, state)[0] == OLD
    base.step = lambda *_: (OLD, state)
    assert p.step(OWN, 0, 0, H) == (OLD, state)

    def reject(v, old, routes, *, require_three):
        assert require_three and old == OLD and routes == [NEW]
        return set()

    monkeypatch.setattr(rail.pursuit, "screen", reject)
    assert rail.alternative(position(), OLD) is None


def continuation(board, moves):
    game = Game(board, 0)
    return [game.step(tuple(m)) for m in [*(e[1:3] for e in H), *moves]]


def test_scan_does_not_need_the_public_combat_result():
    assert list(rail_retreat.forks(OWN, 0, H)) == []
    for code in (1, 2, 3):
        assert list(rail_retreat.forks(OWN, 0, H + [[0, *OLD, code, -1, -1]])) == [4]


def test_account_active_passive_and_rear_capture():
    v = position()
    b = next(b for b in (army(v, k) for k in range(100)) if b[19] in (-7, -8))
    line = continuation(b, [OLD, (19, 49)])
    direct = rail_case.trace(b, 0, line, 4, 44)
    assert direct == {"rank": 7, "bomb": 5, "active": True, "trade": -b[24], "lost": 6}
    after = continuation(b, [NEW, (39, 44)])
    passive = rail_case.trace(b, 0, after, 4, 44)
    assert passive == {"rank": 7, "bomb": 6, "active": False, "trade": -b[24]}
    assert rail_case.metrics([(direct, 4), (passive, 4)])["lost"] == 1
    with pytest.raises(ValueError, match="wrong replay"):
        rail_case.trace(b, 0, H + [[0, *OLD, 0, -1, -1]], 4, 44)


def test_count_only_eight_plies_including_fork():
    early = {"bomb": 12, "active": True, "trade": 5, "lost": 12}
    late = {"bomb": 13, "active": False, "trade": 6, "lost": 13}
    assert rail_case.metrics([(early, 4), (late, 4)]) == {
        "active": 1,
        "low": 1,
        "lost": 1,
        "retained": 1,
    }


def test_forecast_uses_matching_samples_and_counts_only_active_exchanges(monkeypatch):
    from types import SimpleNamespace

    from scripts import rail_forecast as forecast

    b = army(position(), 0)
    h = continuation(b, [OLD])
    assert forecast.bombs(b, h) == 2
    assert forecast.bombs(b, continuation(b, [NEW, (39, 44)])) == 1
    base = SimpleNamespace(actor=SimpleNamespace(search=SimpleNamespace(replies=None)))

    # Make the real side of the comparison follow each forced start for eight plies.
    def step(own, seat, first, line, plan):
        assert all(r >= 0 for r in own)
        v = reconstruct(own, seat, first, line)
        return rotate(v.actions[0], seat), None

    base.step = step
    monkeypatch.setattr(forecast.games.ev.web, "player", base, raising=False)

    def advance(_actor, sims):
        for s in sims:
            v = s.decision()
            if any(x < 0 and x not in (-12, -13) for x in v.board):
                pytest.fail("opposing ranks reached rollout")
            s.move(v.actions[0])

    monkeypatch.setattr(forecast.paired, "advance", advance)
    monkeypatch.setattr(
        forecast.early, "draws", lambda _base, v, u, bank: ([army(v, 3)], 1)
    )
    jobs = list(forecast.sample(base, object()))
    assert len(jobs) == 4
    for job in jobs:
        row = forecast.compare(job)
        assert row["same"] == [True] * 8 and row["conditioned"] == [True] * 7
        assert row["full"] == row["fast"]
    job = jobs[0]
    with pytest.raises(ValueError, match="different start"):
        forecast.compare((*job[:-1], jobs[1][-1]))


@pytest.mark.parametrize("count", [0, 1, 2])
def test_inverse_replay_requires_each_move_and_propagates_the_opponents_plan(
    count, monkeypatch
):
    from types import SimpleNamespace

    from junqi.envs.game import private_setup
    from scripts import rail_belief as belief

    b = army(position(), 2)
    calls = []

    def step(own, side, first, h, plan):
        assert own == (private_setup(b, 1) if side else private_setup(b, 1)[::-1])
        assert side == 1 - first and len(h) in (1, 3)
        assert plan == (None if len(h) == 1 else "follow")
        calls.append((side, len(h)))
        v = reconstruct(own, side, first, h)
        required = rotate(H[len(h)][1:3], 1)
        assert required in v.actions
        move = (
            required
            if len(h) // 2 < count
            else next(x for x in v.actions if x != required)
        )
        return rotate(move, side), "follow"

    monkeypatch.setattr(
        belief.games.ev.web, "player", SimpleNamespace(step=step), raising=False
    )
    assert belief.match((0, b)) == {"index": 0, "hits": count}
    assert len(calls) == (4 if count else 2)


def test_only_consistent_boards_and_both_replies_enter_the_paired_sample():
    from scripts import rail_belief as belief

    pool = [army(position(), i) for i in range(3)]
    impossible = pool[0][:30]
    # Any attacking rank at most four is inconsistent with beating our battalion.
    impossible[29] = -4
    assert list(belief.compatible([impossible, pool[0][:30]])) == pool[:1]
    counts = [{"index": k, "hits": k} for k in range(3)]
    assert belief.select(pool, counts) == [(2, pool[2], 0), (2, pool[2], 1)]
    with pytest.raises(ValueError, match="incomplete"):
        belief.select(pool, counts[::-1])
    with pytest.raises(ValueError, match="mismatched"):
        rail_case.report([{"index": 0, "option": 0}, {"index": 1, "option": 1}])
