"""Stationary attacks, real exchange continuations and information boundaries."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge191
from junqi.envs.game import rotate
from junqi.search import exchange211 as ex
from junqi.search.opening_vote import mirror
from junqi.search.reflection import action
from scripts import audit211, effect211, officer211
from scripts.branch_audit import unchanged
from scripts.fresh198 import player
from scripts.worlds208 import example

CASES = json.loads(Path(__file__).with_name("exchange211.json").read_text())


@pytest.fixture(scope="module")
def base():
    if not all(
        (Path(__file__).resolve().parents[1] / name).is_file()
        for name in challenge191.FILES
    ):
        pytest.skip("requires 191 model files")
    torch.set_num_threads(1)
    return player()


@pytest.mark.parametrize(
    ("case", "cell", "ranks", "back"),
    [
        ("commander", 45, (9,), ()),
        ("rail", 50, (7, 8, 9), ()),
        ("forced_return", 46, (9,), ()),
        ("covered", 28, (9,), (9,)),
        ("urgent", 54, (8, 9), ()),
        ("early", 31, (8,), ()),
        ("attack", 25, (9,), ()),
        ("army", 23, (8, 9), ()),
    ],
)
def test_responses_in_both_physical_seats(case, cell, ranks, back):
    v, m, *_ = example(CASES[case])
    rs = ex.replies(v, m)
    assert rs == (ex.Reply(cell, ranks, back),)
    assert audit211.certificate(v, m, rs) == len(ranks)
    reflected = ex.Offer(rs, ()).reflected()
    assert ex.replies(mirror(v), action(m)) == reflected.threats
    assert reflected.reflected() == ex.Offer(rs, ())


def test_quiet_and_illegal_or_unmasked():
    v, m, *_ = example(CASES["commander"])
    assert not ex.replies(v, (36, 31))
    with pytest.raises(ValueError, match="illegal"):
        ex.replies(v, (45, 35))
    leaked = list(v.board)
    leaked[35] = -10
    for query in (ex.replies, lambda v, m: ex.propose(None, v, m)):
        with pytest.raises(ValueError, match="unmasked"):
            query(replace(v, board=tuple(leaked)), m)


def test_recapture_of_replier_must_not_be_ignored():
    v, m, *_ = example(CASES["covered"])
    (r,) = ex.replies(v, m)
    with pytest.raises(ValueError, match="third-ply"):
        audit211.certificate(v, m, [replace(r, recoverable=())])
    with pytest.raises(ValueError, match="set of threats"):
        audit211.certificate(v, m, [])
    with pytest.raises(ValueError, match="conditional support"):
        audit211.certificate(v, m, [replace(r, ranks=(7, 9))])


@pytest.mark.parametrize("name", ["urgent", "covered", "army"])
def test_no_escape_or_other_priority(name, base):
    v, m, *_ = example(CASES[name])
    assert ex.replies(v, m)
    assert ex.propose(base.actor, v, m) is None


def test_selection_requires_two_positive_margins():
    assert ex.pick([[1, 2, 5], [2, 2, 1]]) == 0
    assert ex.pick([[3, 4, 7], [0, 4, 0.5]]) == 1
    assert ex.pick([[1, 2, 4], [1, 2, 2]]) == 2
    assert ex.pick([[0, 1, 1], [1, 2, 2]]) == 1
    for bad in (
        [],
        [[], []],
        [[0], [1, 1]],
        [[1, 0], [0, 8.5]],
        [[1, 1], [0, float("nan")]],
    ):
        with pytest.raises(ValueError, match="paired"):
            ex.pick(bad)


def test_hidden_headquarters_swaps_keep_all_other_pieces():
    v, _, _, _ = example(CASES["commander"])
    token = ex.Evidence(v.history).at[35]
    pairs = list(officer211.pairs())
    assert len(pairs) == 14
    for r, ((a, flag, x, *_), (b, other, y, *_)) in enumerate(
        zip(pairs[::2], pairs[1::2], strict=True), 1
    ):
        assert a == b == r and not flag and other
        assert x[token] == -r and y[token] == -10
        assert sorted(x) == sorted(y)
        assert x.index(-12) == y.index(-12)
        assert {i for i in range(60) if x[i] != y[i]} == {token, 4 - x.index(-12)}


@pytest.mark.parametrize("case", ["rail", "attack", "commander"])
def test_actual_model_recomputes_hidden_and_mirror(base, case):
    v, m, f, h = example(CASES[case])
    q = ex.propose(base.actor, v, m)
    assert q is not None
    audit211.safe(v, m, q)
    assert ex.propose(base.actor, mirror(v), action(m)) == q.reflected()
    scores = ex.compare(base.actor, v, m, q)
    assert ex.compare(base.actor, mirror(v), action(m), q.reflected()) == scores
    index = ex.pick(scores)
    if case == "commander":
        assert q.options[0] == (36, 31)
        assert index and q.options[index - 1] == (36, 32)
    for b in ex.draws(v, 2, 919):
        for args in unchanged(v, b, f, h):
            w = ex.reconstruct(*args)
            assert ex.propose(base.actor, w, m) == q
            assert ex.compare(base.actor, w, m, q) == scores
            # The H1 attack is a stress test suggestion. 191 normally takes G2.
            trial = ex.Player(base)
            actual, post = trial.step(*args)
            if case == "commander":
                assert rotate(actual, args[1]) == (36, 31) and not trial.record
            elif case == "rail":
                assert index and trial.record[-1] == index
                assert rotate(actual, args[1]) == q.options[index - 1]
                assert post == ex.mine_guard.Pending(
                    trial.base.step(*args)[1], v, q.options[index - 1], 2
                )
            else:
                assert not index and trial.record[-1] == 0
                assert (actual, post) == base.step(*args)


def test_player_preserves_active_plan_and_spends_its_only_opportunity(monkeypatch):
    def forbidden(*_):
        raise AssertionError("live plan changed")

    monkeypatch.setattr(ex, "propose", forbidden)
    base = SimpleNamespace(step=lambda *_: ((30, 31), ex.State()))
    trial = ex.Player(base)
    args = ([0] * 60, 0, 0, [])
    assert trial.step(*args, object()) == ((30, 31), ex.State())
    done = object()
    base.step = lambda *_: ((30, 31), done)
    assert trial.step(*args) == ((30, 31), done)
    base.step = lambda *_: ((30, 31), ex.State())
    trial.record = (0, None, None, None, 0)
    assert trial.step(*args) == ((30, 31), ex.State())
    with pytest.raises(ValueError):
        ex.Player(base, "other")


def test_score_requires_distinct_moves_and_complete_draws():
    v, m, *_ = example(CASES["commander"])
    with pytest.raises(ValueError, match="choices"):
        ex.compare(None, v, m, ex.Offer((), (m,)))
    with pytest.raises(ValueError, match="incomplete"):
        ex.batch(None, v, (m,), [])


def test_resampling_unit_is_the_layout():
    one = {(f, s): (0, 1, 0.5) for f in range(2) for s in range(2)}
    two = dict.fromkeys(one, (1, 0, 0.5))
    z = effect211.statistics([one, two])
    assert z["prior-base"] == [4, 4, 0, 0, -100, 100]
    assert z["search-base"] == [4, 4, 0, 0, -50, 50]
    with pytest.raises(ValueError):
        effect211.statistics([one, {(0, 1): (0, 1, 0)}])


def test_skip_requires_an_active_plan(monkeypatch):
    v, m, f, h = example(CASES["early"])
    dates = {k: tuple(e[1:3]) for k, e in enumerate(h) if not e[0]}
    dates[len(h)] = m
    agent = SimpleNamespace(
        step=lambda _own, _seat, _first, history, _state: (
            dates[len(history)],
            ex.State(),
        )
    )
    monkeypatch.setattr(effect211, "player", lambda: agent)
    game = (1, ex.opening(v), f, [*h, [0, *m]], 0)
    ply = len(h) + 1
    effect211.check_timing(game, {ply: None}, ply)
    with pytest.raises(ValueError, match="missed first"):
        effect211.check_timing(game, {ply: None}, None)
    agent.step = lambda _own, _seat, _first, history, _state: (
        dates[len(history)],
        object(),
    )
    with pytest.raises(ValueError, match="overrode"):
        effect211.check_timing(game, {ply: None}, ply)
    effect211.check_timing(game, {ply: None}, None)
