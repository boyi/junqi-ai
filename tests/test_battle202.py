"""Test a real fork from a public prefix, without putting hidden ranks in a fixture."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import pytest
import torch
from junqi._engine import Game

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import battle202 as model
from junqi.models.flag_signal import draws
from junqi.search import officer_contact as policy
from junqi.search.advance140 import State
from scripts import fresh202, labels202, metrics202, replies202, report202
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player

ROOT = Path(__file__).resolve().parents[1]
ATTACK = (49, 14)
CAMP = (49, 48)


def case():
    _, b, f = next(fresh202.openings())
    h = json.loads((ROOT / "tests/battle202.json").read_text())
    return b, f, h, reconstruct(private_setup(b, 0), 0, f, h)


@pytest.fixture(scope="module")
def base():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return player()


def test_mixture_distinguishes_loss_trade_and_exposed_capture():
    target = {2: 0.4, 7: 0.1, 10: 0.1, 11: 0.3, 12: 0.1}
    assert model.distribution(7, target, [0.5, 0.25]) == pytest.approx(
        [0.25, 0.25, 0.2, 0.3]
    )
    assert model.distribution(1, {11: 1.0}, [1]) == [0, 1, 0, 0]
    assert model.distribution(10, {12: 1.0}, [1]) == [1, 0, 0, 0]


def test_rail_bend_and_camp_protection():
    b = [0] * 60
    b[5], b[19] = -13, 1
    rows = {5: {1: 0.4, 2: 0.6}}
    assert model.threats(b, 19, 14, rows) == [0.4]
    assert not model.threats(b, 19, 13, rows)
    b[9] = b[10] = 3  # Close both the direct bend and the longer railway detour.
    assert not model.threats(b, 19, 14, rows)
    b[9] = -13
    assert model.threats(b, 19, 14, {**rows, 9: rows[5]}) == [1.0]


def test_zeros_and_checkpoint():
    x = torch.zeros(2, model.WIDTH)
    x[:, :4] = torch.tensor([[0.1, 0, 0.5, 0.4], [0, 0, 1, 0]])
    assert torch.allclose(model.Forecast()(x).softmax(1), x[:, :4])
    d = json.loads((ROOT / "configs/battle202.json").read_text())
    y = model.load(d)(x)
    assert torch.equal(y.isneginf(), x[:, :4] == 0)
    assert (y.exp() <= x[:, :4] * np.exp(4)).all()
    assert model.pack(model.load(d)) == d
    d["net.4.bias"]["shape"] = [2, 2]
    with pytest.raises(ValueError, match="shape"):
        model.load(d)
    net = model.Forecast()
    with torch.no_grad():
        net.net[-1].bias[0] = float("nan")
    d = model.pack(net)
    with pytest.raises(ValueError, match="nonfinite"):
        model.load(d)


def test_reject_unmasked_input():
    _, _, _, v = case()
    board = list(v.board)
    board[14] = -4
    bad = replace(v, board=tuple(board))
    with pytest.raises(ValueError, match="unmasked"):
        model.contacts(None, bad)
    with pytest.raises(ValueError, match="unmasked"):
        policy.consider(None, bad, ATTACK)
    with pytest.raises(ValueError, match="ranks"):
        labels202.label(v.board, ATTACK)


def referee(b, f, h, m):
    def reset():
        g = Game(b, f)
        for e in h:
            assert g.step(tuple(e[1:3])) == e
        return g

    g = reset()
    before = g.get_global_state()[0]
    event = g.step(m)
    if event[3] != 1:
        return before, {2: 3, 3: 2, 4: 0}[event[3]]
    for reply in g.get_legal_actions():
        if reply[1] == m[1]:
            other = reset()
            other.step(m)
            if other.step(reply)[3] in (1, 3):
                return before, 1
    return before, 0


def test_labels_against_actual_referee():
    b, f, h, v = case()
    seen = set()
    for army in (b, *draws(v, 16, 202)):
        for m in v.actions:
            if v.board[m[1]] < 0:
                board, truth = referee(army, f, h, m)
                seen.add(truth)
                assert labels202.label(board, m) == truth
    assert seen == {0, 1, 2, 3}


def test_one_trial_per_match_with_hidden_army_and_seat_changes(base):
    b, f, h, v = case()
    features = model.contacts(base.actor.search, v)
    option = policy.consider(base.actor, v, ATTACK)
    assert option == policy.Option(ATTACK, CAMP, tuple(features[ATTACK]))
    assert not policy.accept(option)
    assert policy.avoid([0.3, 0.5, 0.1, 0.1])
    assert not policy.consider(base.actor, replace(v, quiet=24), ATTACK)
    for army in (b, *draws(v, 2, 20222 + len(h))):
        for args in unchanged(v, army, f, h):
            assert model.contacts(base.actor.search, reconstruct(*args)) == features
            old, new = (rotate(m, args[1]) for m in (ATTACK, CAMP))
            p = policy.Player(base, lambda _: True)
            chosen, state = p.step(*args)
            assert chosen == new and p.trial.option == option
            assert state.promise.root == v and state.promise.move == CAMP
            assert p.step(*args) == (old, p.trial.post)
            keep = policy.Player(base, lambda _: False)
            assert keep.step(*args) == (old, p.trial.post)
            assert keep.trial == p.trial


@pytest.mark.parametrize("before", [False, True])
def test_never_interrupt_defence(before):
    b, f, h, _ = case()
    busy = State(base=object())

    class InProgress:
        def step(self, *args):
            return ATTACK, State() if before else busy

    p = policy.Player(InProgress(), lambda _: True)
    assert p.step(private_setup(b, 0), 0, f, h, busy if before else None)[0] == ATTACK
    assert p.trial is None


def finish(b, f, h, m):
    g = Game(b, f)
    for e in h:
        assert g.step(tuple(e[1:3])) == e
    line = h + [g.step(m)]
    rng = Random(202)
    while not g.is_terminal():
        line.append(g.step(rng.choice(g.get_legal_actions())))
    return line


def test_labels_equivariant_including_unplayed(base):
    b, f, h, _ = case()
    line = finish(b, f, h, ATTACK)

    def rows(*args):
        return list(labels202.extract(*args, base.actor.search))

    result = rows(b, f, line)
    assert result == rows(*games.orient(b, f, line, 1))
    assert {r[-1] for r in result} == {False, True}
    assert (len(h), ATTACK, 1, True) in [(k, m, y, p) for k, m, _, y, p in result]
    with pytest.raises(ValueError, match="incomplete"):
        rows(b, f, h)


def test_report_replays_both_lines_and_validates_pairing():
    b, f, h, _ = case()
    original = finish(b, f, h, ATTACK)
    alternate = finish(b, f, h, CAMP)
    score = games.ev.arena.result(b, f, alternate)
    row = {
        "ply": len(h) + 1,
        "decision": {"search": ATTACK, "prior": CAMP},
        "contact": [True, False],
        "tail": alternate[len(h) :],
        "score": score,
    }
    assert report202.reversal(b, f, original, row) == "decline"
    with pytest.raises(ValueError, match="outcome"):
        report202.reversal(b, f, original, {**row, "score": score + 1})
    with pytest.raises(ValueError, match="inconsistent"):
        report202.reversal(b, f, original, {**row, "contact": [True, True]})
    with pytest.raises(ValueError, match="boards"):
        report202.interval([1] * 72)
    assert np.allclose(report202.interval([1, 0, -1, 0] * 36), 0)
    p = torch.tensor([[0.75, 0.25, 0, 0], [0, 0, 0, 1]])
    assert metrics202.metrics(p, [0, 3]) == pytest.approx([-np.log(0.75), 0.125, 2])
    with pytest.raises(ValueError, match="probabilities"):
        metrics202.metrics(p, [2, 3])


def test_commander_exchange_is_visible_without_revealing_the_defender(base):
    # Block 27. B2 has four possible ranks and B5 is known from public
    # results. B1-B2 exposes our army commander, B1-C2 enters a camp.
    _, b, f = list(fresh202.openings())[52]
    h = json.loads((ROOT / "tests/exposed202.json").read_text())
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    assert v.board[5] == 8 and (5, 11) in v.actions
    _, rows = model.beliefs(base.actor.search, v)
    assert set(rows[6]) == {4, 5, 6, 7}
    assert rows[9] == {8: 1.0}
    assert not model.threats(v.board, 5, 11, rows)
    contact = model.contacts(base.actor.search, v)[5, 6]
    assert contact[:4] == pytest.approx([0, 1, 0, 0])
    learned = model.load(json.loads((ROOT / "configs/battle202.json").read_text()))
    assert learned(torch.tensor([contact])).softmax(1).tolist() == [[0, 1, 0, 0]]
    for army in (b, *draws(v, 8, 202027)):
        assert referee(army, f, h, (5, 6))[1] == 1
        for args in unchanged(v, army, f, h):
            obs = reconstruct(*args)
            assert model.contacts(base.actor.search, obs)[5, 6] == contact
    assert base.step(own, 0, f, h)[0] == (5, 11)


def test_possible_counterattack_need_not_be_played():
    b, f, h, _ = case()
    g = Game(b, f)
    for e in h:
        assert g.step(tuple(e[1:3])) == e
    prefix = h + [g.step(ATTACK)]
    other = next(m for m in g.get_legal_actions() if m[1] != ATTACK[1])
    skipped = prefix + [g.step(other)]
    assert replies202.reply(b, f, skipped, len(h)) == "exposed-other"
    traded = prefix + [[1, 13, 14, 3, -1, -1]]
    assert replies202.reply(b, f, traded, len(h)) == "exposed-taken"
    traded[-1][3] = 2
    with pytest.raises(ValueError, match="bad reply"):
        replies202.reply(b, f, traded, len(h))
