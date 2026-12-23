"""The order-free defence score averages predictions, not chosen actions."""

from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.balanced import sample
from junqi.search.defences import DefenceNet, danger, features, predict, recommendation
from junqi.search.evidence import Evidence
from junqi.search.paired import PairedValue
from junqi.web.service import BUNDLED
from scripts.confirm_candidate import prefix


CASES = json.loads(Path(__file__).with_name("balanced_cases.json").read_text())


@pytest.fixture(scope="module")
def actor(tmp_path_factory):
    torch.set_num_threads(1)
    torch.manual_seed(2301)
    data = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    data.update(raid=True, coverage=True, contain=True, intercept=True, confirm=True,
                paired=PairedValue().state_dict(), paired_margin=1,
                defences=DefenceNet().state_dict(), relay=True, balanced=True, pooled=True)
    path = tmp_path_factory.mktemp("pooled") / "policy.pt"
    torch.save(data, path)
    return load_actor(path)


def inputs(actor, name):
    case = CASES[name]
    v = prefix(case)
    assert prefix(case, 1) == v
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    boards = list(sample(v, e, rows))
    moves = list(map(tuple, case["moves"]))
    return v, moves, [1 / len(v.actions)] * len(v.actions), boards, danger(v, boards, moves)


@torch.no_grad()
def test_all_1820_quartets_equal_literal_four_board_replays(actor):
    v, moves, prior, boards, counts = inputs(actor, "regression")
    # Nonlinear scores with visible variation. Use the old four-board code
    # as the oracle, keeping the entire multiset for counts and combat.
    def value(x):
        return (x[:, :60].float() * torch.arange(60)).sum(1).remainder(11) - 5

    def net(x):
        return torch.stack((x[..., 1].square(), x[..., 3] * x[..., 2]), dim=-1)

    boards[0] = boards[-1].copy()
    boards.sort()
    counts = danger(v, boards, moves)
    expected = []
    for ids in combinations(range(16), 4):
        order = list(ids) + [k for k in range(16) if k not in ids]
        legacy = features(value, v, moves, prior, [boards[k] for k in order], counts)
        expected.append(legacy)
    x = features(value, v, moves, prior, boards, counts, pooled=True)
    assert x.shape == (len(moves), 1820, 19)
    torch.testing.assert_close(x, torch.stack(expected, 1), atol=0, rtol=0)
    mean = predict(net, x)
    torch.testing.assert_close(mean, torch.stack([net(t) for t in expected]).double().mean(0))
    assert not torch.allclose(mean, net(x.mean(1)).double())
    with pytest.raises(ValueError, match="16 boards"):
        features(value, v, moves, prior, boards[:-1], counts, pooled=True)


@pytest.mark.parametrize("name", CASES)
@torch.no_grad()
def test_unchanged_by_permutation_and_side(actor, name):
    v, moves, prior, boards, counts = inputs(actor, name)
    rev = replace(v, actions=v.actions[::-1])
    value, net = actor.search.value, actor.search.defences
    x = features(value, v, moves, prior, boards, counts, pooled=True)
    Random(23).shuffle(boards)
    y = features(value, rev, moves[::-1], prior[::-1], boards, counts[::-1], pooled=True)
    torch.testing.assert_close(x, y.flip(0))
    torch.testing.assert_close(predict(net, x), predict(net, y).flip(0))
    z = features(value, v, moves, prior, boards, counts, pooled=True)
    assert torch.equal(x, z)
    assert probabilities(actor, v) == pytest.approx(probabilities(actor, rev)[::-1])


def test_choose_once_after_averaging_both_heads():
    x = torch.tensor([[[0.5, 0.8], [0.5, 0.3]],
                      [[0.0, 0.7], [0.0, 0.6]],
                      [[0.0, 1.0], [0.0, 1.0]]])
    # Last candidate has the highest score, but misses the second risk check.
    outputs = torch.tensor([[[0.8, 0.4], [0.3, 0.2]],
                            [[0.7, 0.1], [0.6, 0.3]],
                            [[1.0, 0.0], [1.0, 0.8]]])
    assert recommendation(lambda _: outputs, x, 0) == pytest.approx((1, 0.1, 0.1))
    assert recommendation(lambda _: outputs, x, 1) is None


def test_pooled_setting_requires_balanced_model(tmp_path):
    payload = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    assert not load_actor(BUNDLED["TACTIC-010"]).search.pooled
    for setting in (True, "yes", 1):
        path = tmp_path / "bad.pt"
        torch.save(dict(payload, pooled=setting), path)
        with pytest.raises(ValueError, match="pooled"):
            load_actor(path)
