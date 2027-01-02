"""Public decisions and referee bookkeeping for the bomb experiment."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from junqi.envs.game import bucket, rotate
from junqi.models.flag_signal import draws
from junqi.search import bomb_exit, mine_guard
from junqi.search.advance140 import Promise, State
from junqi.search.rescue import Defence
from scripts import choose195, open195, result195, worlds195
from scripts.branch_audit import unchanged

OLD = (44, 19)
NEW = (52, 46)


def test_opening_changes_two_own_cells_only():
    rows = list(open195.schedule())
    assert len(rows) == 96
    for i in range(0, len(rows), 4):
        a, b, c, d = rows[i : i + 4]
        assert b == (*a[:3], 1) and d == (*c[:3], 1)
        assert a[3] == c[3] == 0
        assert a[2][:30] == c[2][:30]
        assert [j for j in range(60) if a[2][j] != c[2][j]] == [52, 57]
        assert choose195.exchange(a[2][30:]) == c[2][30:]
        assert all(
            bucket(x) == 9
            for x in (a[2][30:], c[2][30:], open195.games.flip(c[2])[30:])
        )
    with pytest.raises(ValueError):
        choose195.exchange(rows[0][2])
    for seed in choose195.SEEDS:
        assert all(bucket([-x for x in b[::-1]]) < 8 for b in choose195.opponents(seed))


def test_forecast_scores_both_initiatives_from_our_side(monkeypatch):
    _, half = next(choose195.jobs())
    opponent = next(choose195.opponents(7))
    monkeypatch.setattr(choose195, "opponents", lambda seed: [opponent])

    def finish(actor, sims):
        assert len(sims) == 4
        a, b, c, d = (s.decision() for s in sims)
        assert list(a.board[30:]) == half and list(b.board[30:]) == choose195.exchange(
            half
        )
        assert c == d and list(c.board[30:]) == [-x for x in opponent[::-1]]
        assert all(x in (0, -13) for v in (a, b, c, d) for x in v.board[:30])
        return [0, 1, 1, 0]

    monkeypatch.setattr(choose195, "finish", finish)
    assert choose195.forecast(None, half, 7) == 2
    assert choose195.choose([1, 2])
    assert not choose195.choose([1, 0])
    with pytest.raises(ValueError):
        choose195.choose([2])


def test_confirmed_superior_and_covered_exit():
    v, _, _ = worlds195.case()
    d = Defence(v)
    assert d.guard.known[45] == {8}
    assert bomb_exit.trapped(v.board) == (57,)
    assert bomb_exit.propose(v, OLD) == NEW
    assert bomb_exit.propose(v, NEW) is None
    assert mine_guard.holds(d, NEW, 3, 50000)
    assert bomb_exit.propose(replace(v, quiet=66), OLD) is None
    b = list(v.board)
    b[45] = -8
    with pytest.raises(ValueError, match="unmasked"):
        bomb_exit.propose(replace(v, board=tuple(b)), OLD)
    with pytest.raises(ValueError, match="illegal"):
        bomb_exit.propose(v, (45, 46))


def test_no_plan_replaced_and_no_veto_bypassed(monkeypatch):
    v, f, h = worlds195.case()
    player = bomb_exit.Player(
        SimpleNamespace(actor=None, step=lambda *args: (OLD, State()))
    )
    own = next(draws(v, 1, 19511))
    own = [max(0, x) for x in own]
    for busy in (State(base=object()), State(promise=Promise(v, OLD))):
        assert player.step(own, 0, f, h, busy) == (OLD, State())
    monkeypatch.setattr(mine_guard, "holds", lambda *args: False)
    assert player.step(own, 0, f, h) == (OLD, State())


def test_same_plan_for_both_seats_and_hidden_substitutions():
    v, f, h = worlds195.case()

    def step(own, seat, *args):
        return rotate(OLD, seat), State(warned=True)

    player = bomb_exit.Player(SimpleNamespace(actor=None, step=step))
    for b in draws(v, 4, 19509):
        for args in unchanged(v, b, f, h):
            a, post = player.step(*args)
            assert rotate(a, args[1]) == NEW
            assert post == bomb_exit.Cover(State(warned=True), v, NEW, 2)


def test_referee_tracks_original_bomb_through_quiet_and_combat():
    b = [0] * 60
    b[57], b[45], b[52], b[50] = 10, -8, 2, 10
    h = [[0, 52, 46, 0, -1, -1], [1, 45, 51, 0, -1, -1], [0, 57, 52, 0, -1, -1]]
    r = {"board": b, "swapped": 0, "events": h + [[1, 51, 52, 3, -1, -1]]}
    assert result195.bomb(r) == (True, 8, False)
    assert b[57] == 10
    assert result195.bomb(dict(r, events=h[:2])) == (False, None, None)


def test_independent_replica_and_paired_scoring():
    batches = [list(open195.schedule(confirm)) for confirm in (False, True)]
    halves = [{tuple(b[30:]) for _, _, b, _ in batch} for batch in batches]
    assert not halves[0] & halves[1]
    rows = [
        {"board": b, "first": first, "score": score}
        for (_, _, b, first), score in zip(batches[0][:4], (0, 1, 1, 0.5), strict=True)
    ]
    p = {"block": 0, "half": rows[0]["board"][30:], "panels": [1, 1], "swap": True}
    assert result195.choices(rows, [p]) == [(0, 1, 1), (1, 0.5, 0.5)]
    with pytest.raises(ValueError, match="forecast"):
        result195.choices(rows, [dict(p, swap=False)])
    rows[3]["first"] = 0
    with pytest.raises(ValueError, match="initiative"):
        result195.choices(rows, [p])
