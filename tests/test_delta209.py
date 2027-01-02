"""Masked training examples and deployed-policy boundaries for paired returns."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import challenge191
from junqi.models import delta209 as model
from junqi.models.flag_signal import draws
from junqi.search import delta209 as p
from junqi.search.opening_vote import mirror
from junqi.search.pair209 import available, canonical
from scripts import branches209, effect209, fit209, roll209, table209
from scripts.branch_audit import unchanged
from scripts.fresh198 import player
from scripts.worlds208 import example

CASES = json.loads(branches209.CASES.read_text())
SLIPS = json.loads(branches209.CASES.with_name("slips209.json").read_text())


@pytest.fixture(scope="module")
def base():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("needs the frozen player")
    torch.set_num_threads(1)
    return player()


@pytest.fixture(scope="module")
def nets():
    if not (path := os.environ.get("JUNQI_DELTA209")):
        pytest.skip("set JUNQI_DELTA209 to the trained joint.pt")
    return model.load(path)


def test_group_partition():
    ids = np.arange(19).repeat(3)
    tr, val, test = fit209.split(ids)
    assert not np.any(tr & val | tr & test | val & test)
    assert np.all(tr | val | test) and set(ids[test]) == {16, 17, 18}
    assert set(ids[val]) == {14, 15}
    with pytest.raises(ValueError):
        fit209.split(ids[:-3])


def test_paired_targets_and_order():
    hit = [1, 1, 1, 11, "flag"]
    wait = [0, 0, 0, 23, "blocked"]
    trade = [0.5, 3, 0, 91, "quiet"]
    y = table209.targets([hit, wait, trade, wait] * 2)
    assert np.allclose(y, [0.75, 0.75, 0, 0, 0.5, 0, 0.25])
    with pytest.raises(ValueError):
        table209.targets([wait, hit] * 4)
    with pytest.raises(ValueError):
        table209.targets([hit, wait])
    with pytest.raises(ValueError):
        table209.targets([hit, [1, 0, 0, 1, "quiet"]] * 4)


def test_invalid_offers_and_no_unexplained_scores():
    key = (1, 0, 1)
    job = (key, None, 1, [[0, 2, 3, 0, -1, -1]], 1.0)
    no = {"score": 1.0, "screen": False}
    row = {"key": list(key), "base": 1.0, "offers": [], "net": no, "confirmed": no}
    assert effect209.lines(job, row)["net"] == job[3]
    for extra in (
        {"net": dict(no, score=0.0)},
        {"key": [1, 0, 0]},
        {"confirmed": dict(no, screen=True)},
        {"offers": [{"ply": 0}]},
    ):
        with pytest.raises(ValueError):
            effect209.lines(job, row | extra)


@pytest.mark.parametrize("r", CASES)
def test_reject_visible_enemy_rank_or_illegal_move(r):
    v, old, *_ = example(r)
    assert available(v, old)
    assert not available(replace(v, quiet=60), old)
    with pytest.raises(ValueError, match="illegal"):
        available(v, (-1, 0))
    board = list(v.board)
    board[v.history[-1][2]] = -5
    with pytest.raises(ValueError, match="unmasked"):
        p.propose(None, None, replace(v, board=tuple(board)), old)


@pytest.mark.parametrize("r", CASES)
def test_no_referee_or_labels_in_features(base, r):
    v, old, _, _ = example(r)
    pair, ref, flip = canonical(base.actor, v, old)
    m = pair.other(ref)
    assert (p.action(m) if flip else m) == tuple(r["new"])
    assert pair.view.board.index(12) == 58
    assert canonical(base.actor, mirror(v), p.action(old)) == (pair, ref, not flip)
    row = roll209.metadata(pair)
    assert set(row) == {"own", "events", "hit", "quiet"}
    before = roll209.unpack(row)
    after = roll209.unpack(row | {"game": 777, "paths": [1], "group": 99, "score": -1})
    assert before == after == pair
    x = model.encode(base.actor, before)
    assert len(x) == model.WIDTH and model.encode(base.actor, after) == x
    assert np.isfinite(x).all()
    sims = list(roll209.worlds(pair, 2))
    for hit, quiet in zip(sims[::2], sims[1::2], strict=True):
        assert hit.opponent.history[:-1] == quiet.opponent.history[:-1]
        assert hit.prefix[0][1:3] == pair.hit and quiet.prefix[0][1:3] == pair.quiet
    with pytest.raises(ValueError):
        pair.other((-1, 0))


def test_confirm_veto_budget_and_plan(monkeypatch, base):
    row = CASES[0]
    v, old, f, h = example(row)
    args = [0] * 30 + row["own"], 0, f, h
    new = tuple(row["new"])
    a = SimpleNamespace(actor=base.actor, step=lambda *args: (old, p.State()))
    monkeypatch.setattr(p, "score", lambda *args: 0.25)
    monkeypatch.setattr(p, "replay", lambda *args: 0.0)
    assert p.Player(a, None).step(*args)[0] == old
    plain = p.Player(a, None, confirm=False)
    assert plain.step(*args)[0] == new
    assert plain.step(*args)[0] == old
    monkeypatch.setattr(p, "replay", lambda *args: 0.25)
    yes = p.Player(a, None)
    assert yes.step(*args, p.State(base=object()))[0] == old
    assert yes.change is None
    assert yes.step(*args)[0] == new
    monkeypatch.setattr(p.mine_guard, "coverage_status", lambda *args: None)
    assert p.propose(base.actor, None, v, old) is None


@pytest.mark.parametrize("source", ["score", "replay"])
def test_reject_nonfinite_estimate(monkeypatch, base, source):
    v, old, _, _ = example(CASES[0])
    monkeypatch.setattr(p, "score", lambda *args: 0.25)
    monkeypatch.setattr(p, "replay", lambda *args: 0.25)
    assert p.propose(base.actor, None, v, old) is not None
    monkeypatch.setattr(p, source, lambda *args: float("nan"))
    assert p.propose(base.actor, None, v, old) is None


@pytest.mark.parametrize("r", CASES + SLIPS)
def test_trained_choice_on_new_armies_both_seats(base, nets, r):
    v, old, f, h = example(r)
    offer = p.propose(base.actor, nets, v, old)
    assert offer.move == tuple(r["new"]) and not offer.accepts(True)
    assert p.propose(base.actor, nets, mirror(v), p.action(old)) == offer.reflected()
    seen = set()
    for b in draws(v, 2, 209123):
        seen.add(tuple(b))
        for args in unchanged(v, b, f, h):
            trial = p.Player(base, nets, confirm=False)
            raw, state = trial.step(*args)
            assert p.rotate(raw, args[1]) == offer.move
            assert trial.change == (len(h), old, offer)
            assert (state.root, state.move, state.depth) == (v, offer.move, 2)
            raw, _ = p.Player(base, nets).step(*args)
            assert p.rotate(raw, args[1]) == old
    assert len(seen) == 2


def protected_case():
    row = json.loads(Path(__file__).with_name("protect209.json").read_text())
    return row, example(row)


def test_no_immediate_answer():
    from junqi.search.protect209 import free_take

    row, (v, old, _, _) = protected_case()
    assert old == (9, 54) and v.board[9] == 9
    assert free_take(v, old) and free_take(mirror(v), p.action(old))
    assert not free_take(v, tuple(row["new"]))
    risk, attack, *_ = example(CASES[1])
    assert not free_take(risk, attack)
    with pytest.raises(ValueError):
        free_take(v, (-1, 0))


def test_veto_keeps_exact_incumbent_state(base, nets):
    from junqi.search.protect209 import Protected

    row, (v, old, f, h) = protected_case()
    for army in draws(v, 2, 20988):
        for args in unchanged(v, army, f, h):
            expected = base.step(*args)
            agent = Protected(base, nets)
            assert agent.step(*args) == expected
            assert agent.vetoed
            assert agent.trial.change[:2] == (len(h), old)
            assert agent.trial.change[2].move == tuple(row["new"])


def test_assignment_weights_change_only_hidden_ranks(base):
    from scripts.condition209 import armies

    v, _, f, h = example(CASES[0])
    samples = list(armies(base.actor.search, v))
    assert len(samples) == 4 and samples == list(armies(base.actor.search, v))
    assert len({tuple(b) for b in samples}) > 1
    for b in samples:
        assert len(list(unchanged(v, b, f, h))) == 2
