"""Public regression fixtures: only our half and the observed moves."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge191
from junqi.models.flag_signal import draws
from junqi.search import sample208 as p
from scripts import duel208, effect208, worlds208
from scripts.branch_audit import unchanged
from scripts.fresh198 import player

ROWS = json.loads(worlds208.CASES.read_text())


@pytest.fixture(scope="module")
def base():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires the frozen weights")
    torch.set_num_threads(1)
    return player()


def test_support_is_a_strict_majority():
    x, y, z = (1, 2), (2, 3), (3, 4)
    assert p.majority((x, y, y, z, x)) is None
    assert p.Panel((x, y, y, x, y), (x,)).offer() is None
    assert p.Panel((x, y, y, x, y), (y,)).offer() == y
    assert p.Panel((x,), (x,)).offer() == x
    with pytest.raises(ValueError):
        p.majority(())
    with pytest.raises(ValueError):
        p.Player(None, 3)


@pytest.mark.parametrize("r", ROWS, ids=["marshal", "risk", "trade"])
def test_only_verified_quiet_opportunities(r):
    v, old, _, _ = worlds208.example(r)
    capture = tuple(r["safe"][0])
    assert len(r["own"]) == 30 and all(0 <= x <= 12 for x in r["own"])
    assert p.available(v, old)
    assert capture in p.targets(p.Defence(v))
    assert not p.available(v, capture)
    assert not p.available(replace(v, quiet=64), old)
    with pytest.raises(ValueError, match="illegal"):
        p.available(v, (-1, 0))
    board = list(v.board)
    board[capture[1]] = -5
    with pytest.raises(ValueError, match="unmasked"):
        p.panel(None, replace(v, board=tuple(board)), old)


def test_cutoff_and_winning_reference(monkeypatch):
    v, old, *_ = worlds208.example(ROWS[2])
    m = tuple(ROWS[2]["safe"][0])
    monkeypatch.setattr(p, "votes", lambda *args: (p.action(m),) * 5)
    monkeypatch.setattr(p.mine_guard, "coverage_status", lambda *args: None)
    assert p.panel(None, v, old).offer() is None
    monkeypatch.setattr(
        p.blockade, "analyze", lambda *args: SimpleNamespace(can_win=True)
    )
    assert p.panel(None, v, old) is None


def test_no_interruption_or_second_change(monkeypatch):
    row = ROWS[2]
    v, old, f, h = worlds208.example(row)
    new = tuple(row["safe"][0])
    args = [0] * 30 + row["own"], 0, f, h
    post = p.State()
    pending = p.mine_guard.Pending(post, v, new, 2)
    base = SimpleNamespace(actor=None, step=lambda *args: (old, post))
    monkeypatch.setattr(p, "panel", lambda *args, **kwargs: p.Panel((new,) * 5, (new,)))
    trial = p.Player(base)
    assert trial.step(*args, pending) == (old, post)
    assert trial.change is None
    base.step = lambda *args: (old, pending)
    assert trial.step(*args) == (old, pending)
    base.step = lambda *args: (old, post)
    assert trial.step(*args) == (new, pending)
    assert trial.change[:3] == (len(h), old, new)
    assert trial.step(*args) == (old, post)


@pytest.mark.parametrize("r", ROWS, ids=["marshal", "risk", "trade"])
def test_draws_physical_seats_and_hidden_substitution(base, r):
    v, old, f, h = worlds208.example(r)
    votes = tuple(map(tuple, r["votes"]))
    good = tuple(map(tuple, r["safe"]))
    search = base.actor.search
    assert p.panel(base.actor, v, old, n=10) == p.Panel(votes, good)
    panel = p.panel(base.actor, v, old)
    assert panel.ballots == votes[:5]
    assert p.panel(base.actor, v, old, n=1).ballots == votes[:1]
    assert p.panel(base.actor, v, old, start=5).ballots == votes[5:]
    assert p.panel(base.actor, p.mirror(v), p.action(old)) == panel.reflected()
    expected = panel.offer() or old
    seen = set()
    for army in draws(v, 3, 208):
        seen.add(tuple(army))
        for args in unchanged(v, army, f, h):
            assert p.rotate(base.step(*args)[0], args[1]) == old
            trial = p.Player(base)
            move, post = trial.step(*args)
            assert p.rotate(move, args[1]) == expected
            if expected != old:
                assert trial.change == (len(h), old, expected, panel)
                assert (post.root, post.move, post.depth) == (v, expected, 2)
            else:
                assert trial.change is None
    assert len(seen) > 1
    assert base.actor.search is search
    assert not isinstance(search, p.Draw)


def test_strict_survey_and_paired_statistics():
    r = ROWS[2]
    key = (1, 0, 1)
    row = {"ballots": r["votes"], "approved": r["safe"], "ply": 1, "original": r["old"]}
    record = {"key": list(key), "rows": [row]}
    job = (key, None, 1, [[0, *r["old"]]], 1)
    assert list(duel208.survey(job, record)) == [row]
    assert duel208.panel_at(row, 5).offer() == tuple(r["safe"][0])
    with pytest.raises(ValueError):
        duel208.panel_at(dict(row, ballots=r["votes"][:-1]), 1)
    with pytest.raises(ValueError):
        list(duel208.survey(job, dict(record, rows=[row, row])))
    unchanged_result = {"score": 1, "screen": True}
    result = {
        "key": list(key),
        "base": 1,
        "one": unchanged_result,
        "five": unchanged_result,
    }
    assert effect208.lines(job, record, result)["five"] == job[3]
    with pytest.raises(ValueError):
        effect208.lines(job, record, dict(result, one=dict(unchanged_result, score=0)))
    with pytest.raises(ValueError):
        effect208.lines(
            job, record, dict(result, five=dict(unchanged_result, screen=False))
        )
    blocks = {1: {(f, s): [0.5, 0.5, 0.5] for f in (0, 1) for s in (0, 1)}}
    blocks[1][0, 1] = [0.5, 0, 1]
    assert effect208.effect(blocks)["five-one"] == [1, 0, 1, 25, 25, 25]
    del blocks[1][1, 1]
    with pytest.raises(ValueError, match="incomplete"):
        effect208.effect(blocks)


def test_support_does_not_convert_votes_into_odds():
    from scripts.risk208 import counts

    v, old, _, _ = worlds208.example(ROWS[2])
    move = tuple(ROWS[2]["safe"][0])
    assert ROWS[2]["votes"][:5].count(list(move)) == 4
    assert counts(v, move) == (103975200, 78288000, 305256000)
    with pytest.raises(ValueError):
        counts(v, old)


def test_other_defence_at_73():
    from scripts import recheck208 as fork

    record = json.loads(Path(__file__).with_name("cover208.json").read_text())
    v, old, f, h = worlds208.example(record)
    assert len(h) + 1 == fork.PLY and old == fork.ORIGINAL
    assert len(v.actions) == 37
    assert set(fork.options(v)) == {fork.TAKE, fork.COVER}
    assert v.board[fork.COVER[1]] == 0
    assert p.targets(p.Defence(v)) == (fork.TAKE,)
    for army in draws(v, 2, 208073):
        assert len(list(unchanged(v, army, f, h))) == 2
