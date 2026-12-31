"""Two historical losses. Fixtures contain our own half and public moves only."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models import paired_margin, position_net, position_value
from junqi.models.policy import load_actor
from junqi.search import value_search
from junqi.search.sortie import Evaluation
from junqi.search.tree import Simulation
from scripts.recall_trial import verify
from scripts.window_audit import worlds


def case(n):
    row = json.loads(Path(__file__).with_name("value_views.json").read_text())[str(n)]
    events = row["events"]
    return reconstruct([0] * 30 + row["own"], 0, events[0][0], events), list(
        map(tuple, row["moves"])
    )


@pytest.mark.parametrize("n", [24, 203])
def test_same_features_after_rotation_and_private_replacement(n):
    v, moves = case(n)
    expected = [position_value.encode(v, m) for m in moves]
    assert all(len(x) == position_value.WIDTH for x in expected)
    seen = set()
    for _, b in worlds(v, 42710):
        seen.add(tuple(b))
        for m, x in zip(moves, expected, strict=True):
            s = Simulation(b, v.history)
            assert s.decision() == v
            s.move(m)
            board, _, quiet = s.game.get_observation(0)
            assert x == position_value.features(board, s.history, quiet)
            mem = Memory(private_setup(b, 0)[::-1], 1, 1 - v.history[0][0])
            for p, i, j, k, _, a, h in s.history:
                mem.push(
                    [
                        1 - p,
                        *rotate((i, j), 1),
                        k,
                        59 - h if h >= 0 else -1,
                        59 - a if a >= 0 else -1,
                    ]
                )
            assert x == position_value.features(mem.board[::-1], mem.history, mem.quiet)
    assert len(seen) == 2


def test_reject_private_identity_before_search():
    v, moves = case(203)
    b = list(v.board)
    assert b[29] == -13
    b[29] = -7
    corrupt = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        position_value.encode(corrupt, moves[0])
    with pytest.raises(ValueError, match="unmasked"):
        value_search.forecast(None, None, corrupt, moves)


def test_203_early_gain_masks_later_loss():
    _, moves = case(203)
    q = Evaluation(0.60, 0.26, -0.40)
    early = torch.tensor([[0.315, 0.443, 0.438]] * 3)
    late = torch.tensor([[0.224, 0.184, 0.200]] * 3)
    assert value_search.choose(moves[0], moves, (early, late), q) is None
    late[:, 2] = 0.30
    assert value_search.choose(moves[0], moves, (early, late), q).move == moves[2]
    late[0, 2] = 0.01
    assert value_search.choose(moves[0], moves, (early, late), q) is None


def test_matched_search_independent_of_hidden_setup():
    path = Path(__file__).parents[1] / "experiments/061.pt"
    if not path.exists():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    actor = load_actor(path)
    v, actions = case(24)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(102)
        nets = [position_net.PositionNet(position_value.WIDTH).eval()]

    def policy(obs, moves):
        early, late = value_search.forecast(actor, nets, obs, moves)
        return early.tolist(), late.tolist()

    expected = policy(v, actions)
    verify(v, actions, expected, policy=policy)
    swapped = policy(v, actions[::-1])
    for left, right in zip(expected, swapped, strict=True):
        np.testing.assert_allclose(left, np.array(right)[:, ::-1], atol=1e-6)


def test_comparing_identical_moves_has_zero_margin():
    rng = np.random.default_rng(102)
    x = rng.random((12, 6, 2))
    y = rng.choice([-1.0, 0.0, 1.0], size=len(x))
    w = paired_margin.fit(x, y, range(len(x)))
    gain = paired_margin.differences(x) @ w
    assert np.allclose(paired_margin.differences(x[:, :, ::-1]) @ w, -gain)
    assert not paired_margin.differences(x[:, :, [0, 0]]).any()
    with pytest.raises(ValueError):
        paired_margin.fit(x, y, [0] * len(x))
