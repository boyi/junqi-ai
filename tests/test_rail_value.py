"""Regression checks for causal inputs, labels, augmentation and branch selection."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import rail_value as rv
from scripts import value_report as ev
from scripts import value_sample as samples
from scripts import value_train as fit

CASES = json.loads(Path(__file__).with_name("intent_misses.json").read_text())


def observation(row):
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["history"])


@pytest.mark.parametrize("row", CASES)
def test_identical_value_on_swapped_seats_and_different_hidden_armies(row):
    own = [0] * 30 + row["own"]
    v = observation(row)
    u = reconstruct(own[::-1], 1, 1 - row["first"], list(map(reverse, row["history"])))
    assert v == u
    m = fit.policy(None)
    a = tuple(row["old"])
    b = next(b for b in v.actions if b != a)
    q = m.values(v, a, b)
    assert m.values(u, a, b) == q
    assert m.choose(SimpleNamespace(root=v, old=a, move=b)) == (q[1] > q[0])
    assert ev.check_worlds(v, a, b, m, q) == 2
    with pytest.raises(ValueError, match="unmasked"):
        m.values(replace(v, board=(-1, *v.board[1:])), a, b)
    with pytest.raises(ValueError, match="illegal"):
        m.values(v, a, (1, 1))


def test_mirror_both_actions_and_static_channels():
    v = observation(CASES[0])
    x = torch.tensor([rv.position(v)], dtype=torch.uint8)
    a = torch.tensor([[[5, 19, 0], [58, 51, 1]]])
    y, b = rv.mirror(x, a)
    assert b.tolist() == [[[9, 15, 0], [56, 53, 1]]]
    assert torch.equal(y[:, 0], x[:, 4])
    z, c = rv.mirror(y, b)
    assert torch.equal(z, x) and torch.equal(c, a)
    net = fit.model()
    assert torch.equal(net.fixed.view(12, 5, -1), net.fixed.view(12, 5, -1).flip(1))
    assert x[..., 0].max() <= 14
    assert x[0, v.history[-1][1], 2] == x[0, v.history[-1][2], 3] == 1


def test_only_selected_child_and_strict_positive_gain():
    same = {"tuned": [0.5, 0.5]}
    high = {"tuned": [0.4, 0.7]}
    low = {"tuned": [0.7, 0.5]}
    assert ev.select({}, "tuned") == "00"
    assert ev.select({"": same, "0": high, "1": None}, "tuned") == "01"
    assert ev.select({"": high, "0": None, "1": low}, "tuned") == "10"
    assert ev.select({"": same, "1": high}, "veto") == "11"
    assert ev.select({"": low, "0": high}, "veto") == "01"


def test_each_child_sees_its_own_prefix_and_returns_to_control():
    b = next(samples.data.plain.gate_positions.pairs(45137, 32))[0]
    own = private_setup(b, 0)
    a, c = Memory(own, 0, 0).decision().actions[:2]

    def play(move):
        game = Game(b, 0)
        h = [game.step(move)]
        h.append(game.step(game.get_legal_actions()[0]))
        u, w = game.get_legal_actions()[:2]
        return h + [game.step(u)], list(w)

    h, w0 = play(a)
    line, w1 = play(c)
    nodes = {
        "": {"at": 0, "old": list(a), "move": list(c)},
        "0": {"at": 2, "old": h[2][1:3], "move": w0},
        "1": {"at": 2, "old": line[2][1:3], "move": w1},
    }
    row = {
        "base": 0.5,
        "nodes": nodes,
        "lines": {
            "1": {"at": 0, "suffix": line, "score": 0},
            "01": {"at": 2, "suffix": [[0, *w0, 4, -1, -1]], "score": 1},
            "11": {"at": 2, "suffix": [[0, *w1, 4, -1, -1]], "score": 1},
        },
    }
    # Scores and fake suffixes are labels here. The referee verifies real records separately.
    r = {"board": b, "first": 0, "events": h}
    root, left, right = samples.paired(r, row)
    assert root[2] == [(0.5, 0, 0), (0, 0, 0)]
    assert left[2] == [(0.5, 0, 0), (1, 1, 0)]
    assert right[2] == [(0, 0, 0), (1, 1, 0)]
    assert left[0] == rv.position(reconstruct(own, 0, 0, h[:2]))
    assert right[0] == rv.position(reconstruct(own, 0, 0, line[:2])) != left[0]
    line[2][3] = 4
    row["lines"]["1"]["score"] = 1
    changed = list(samples.paired(r, row))
    assert changed[0][:2] == root[:2] and changed[0][2] != root[2]
    assert changed[2][:2] == right[:2]
    assert samples.labels(0, [[1, 5, 10, 4, -1, -1]] * 9, 0) == (0, 0, 0)
    assert samples.labels(0, [[1, 5, 10, 4, -1, -1]] * 9, 1) == (0, 0, 1)


@pytest.mark.parametrize("width", [1, 2])
def test_training_round_trip_without_mutating_records(width, tmp_path):
    v = observation(CASES[0])
    x = torch.tensor([rv.position(v)] * 8, dtype=torch.uint8)
    a = torch.tensor([[(*v.actions[j], j) for j in range(width)]] * 8)
    y = torch.tensor([[[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]][:width]] * 8)
    batch = x, a, y
    originals = [t.clone() for t in batch]
    net = fit.model()
    prev = net.head[-1].weight.detach().clone()
    loss = fit.epoch(net, torch.optim.Adam(net.parameters()), batch, torch.Generator())
    assert loss > 0 and not torch.equal(net.head[-1].weight, prev)
    assert all(torch.equal(u, v) for u, v in zip(batch, originals, strict=True))
    path = tmp_path / "weights.pt"
    torch.save(net.state_dict(), path)
    assert rv.Policy(net).values(v, *v.actions[:2]) == fit.policy(path).values(
        v, *v.actions[:2]
    )


def test_no_untrained_defence_bit_for_pretrained_only():
    v = observation(CASES[0])
    net = fit.policy(None, False)
    q = net.values(v, v.actions[0], v.actions[0])
    assert q[0] == q[1]
    scores = torch.zeros(1, 2, 3)
    y = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    assert fit.loss(scores, y) - fit.loss(scores[:, :1], y[:, :1]) == pytest.approx(1.5)


def test_filter_checks_the_current_alarm_and_optional_veto():
    from scripts import value_gate as gate

    assert not gate.allow([0.03, 0, 0], [0.2, 0.8])
    assert not gate.allow([0.5, 1, 0], None)
    assert gate.allow([0.04, 0, 0], None)
    assert gate.allow([0.2, 0, 0], [0.55, 0.5])
    assert not gate.allow([0.2, 0, 0], [0.65, 0.5])
    root = {"at": 0, "x": [0.03, 0, 0], "old": [42, 22]}
    child = {"at": 2, "x": [0.2, 0, 0], "old": [22, 21]}
    row = {"nodes": {"": root, "0": child, "1": None}}
    r = {"board": [0] * 30 + CASES[0]["own"], "events": [], "first": 0}
    assert gate.select(r, row, None) == "01"
    pred = {"": {"tuned": [0.1, 0.6]}, "0": {"tuned": [0.8, 0.3]}}
    assert gate.select(r, row, pred) == "00"


def test_last_mover_at_ply_99_has_only_one_covered_exit():
    from junqi.search.last_mobile import protect
    from scripts.value_escape import first_change

    row = json.loads(Path(__file__).with_name("last_mobile.json").read_text())
    own = [0] * 30 + row["own"]
    first, h = row["first"], row["events"]
    assert first_change(own, first, h) == 84
    for t in (98, 100, 110):
        v = reconstruct(own, 0, first, h[:t])
        assert v == reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, h[:t])))
        assert len({i for i, _ in v.actions}) == 1
        if t == 98:
            assert protect(v, (20, 15)) == (20, 21)
            assert protect(v, (20, 21)) == (20, 21)
            with pytest.raises(ValueError, match="unmasked"):
                protect(replace(v, board=(-1, *v.board[1:])), (20, 15))
            with pytest.raises(ValueError, match="illegal"):
                protect(v, (20, 20))
        else:
            # Several safe replies, or just one legal action.
            assert all(protect(v, a) == a for a in v.actions)
