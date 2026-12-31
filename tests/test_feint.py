"""Synthetic public positions. A player may bring only its own half to inference."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models import feint as inputs
from junqi.models.feint_net import Response, predict
from junqi.models.policy import load_actor
from junqi.search import feint
from scripts.feint_rows import results
from scripts.fit_feint import train
from scripts.recall_trial import verify

CASES = json.loads(Path(__file__).with_name("feint_views.json").read_text())


def case(key):
    d = CASES[key]
    v = reconstruct([0] * 30 + d["own"], 0, d["events"][0][0], d["events"])
    return v, tuple(d["old"]), list(map(tuple, d["opts"]))


@pytest.mark.parametrize("key", CASES)
def test_same_piece_targets_and_masked_replacements(key):
    v, old, opts = case(key)
    assert feint.candidate(v, old)
    assert feint.options(v, old) == opts
    for m in opts:
        assert m[0] == old[0] and feint.targets(v, old) <= feint.targets(v, m)
    path = Path("experiments/061.pt")
    if not path.exists():
        path = Path("junqi/web/tactic061.pt")
    if not path.exists():
        pytest.skip("requires 061")
    torch.set_num_threads(1)
    actor = load_actor(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(103)
        nets = {"joint": [Response().eval()]}

    def policy(u, used):
        x = [inputs.encode(actor.search, u, m) for m in [old, *opts]]
        assert all(a is None or len(a) == inputs.WIDTH for a in x)
        return x, feint.decide(actor, nets, u, used, "joint")

    expected = policy(v, False)
    assert expected[1][0] == old
    verify(v, False, expected, policy=policy)
    assert feint.decide(actor, nets, v, True, "joint") == (old, None)


def test_reject_unmasked_and_invalid_actions():
    v, m, _ = case("23-15")
    b = list(v.board)
    b[b.index(-13)] = -9
    u = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        inputs.encode(None, u, m)
    with pytest.raises(ValueError, match="unmasked"):
        feint.decide(None, None, u, False, "joint")
    with pytest.raises(ValueError):
        feint.consider(None, None, v, (0, 0))


def test_offer_classification():
    a = [[0, 50, 20, 0]]
    b = [*a, [1, 15, 20, 1]]
    assert results(b, 0) == (1, 1)
    assert results([*b, [0, 25, 20, 3]], 0) == (1, 0)
    assert results([*b, [0, 25, 20, 2]], 0) == (1, 1)
    assert results([*a, [1, 15, 20, 2]], 0) == (1, 0)
    assert results([*a, [1, 15, 16, 0]], 0) == (0, 0)


def test_signal_must_reduce_contact_and_loss():
    moves = [(50, 20), (50, 15)]
    a = [0.1, 0.1, 0.8, 0.7]
    b = [0.5, 0.1, 0.6, 0.5]
    assert feint.select("signal", moves, [a, b]).move == moves[1]
    for c in ([0.1, 0.1, 0.6, 0.5], [0.5, 0.1, 0.8, 0.5], [0.5, 0.1, 0.6, 0.7]):
        assert feint.select("signal", moves, [a, c]) is None
    assert feint.select("joint", moves, [a, b]) is None


def test_no_direct_rank_in_readout_or_teacher_in_control():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(103)
        net = Response()
        x = torch.rand(1, inputs.WIDTH).repeat(2, 1)
        x[1, [0, 1, 24, 25, 28]] += 1
        x[1, 41:] += 1
        y = predict([net], x)[0]
        torch.testing.assert_close(y[0, :2], y[1, :2])
        assert (y[:, 3] <= y[:, 2]).all()
        data = torch.zeros(12, inputs.WIDTH + 11)
        data[:, 11:] = torch.rand(12, inputs.WIDTH)
        for mode in ("plain", "joint"):
            data[:, 7] = 0
            left = train(data, mode, 103)
            data[:, 7] = 1
            right = train(data, mode, 103)
            assert all(torch.equal(v, right[k]) for k, v in left.items()) == (
                mode == "plain"
            )


def test_calibration_uses_only_mover_rank_and_held_out_table():
    from junqi.models.feint_calibration import apply, fit

    p = torch.tensor([[0.29, 0.32], [0.29, 0.32], [0.20, 0.10], [0.0, 1.0]])
    rank = torch.tensor([2, 7, 4, 9])
    y = torch.tensor([[0.0, 0.0], [0.5, 0.5], [0.0, 0.0], [0.0, 1.0]])
    table = fit(p, rank, y)
    q = apply(table, p, rank)
    assert (q[0] < p[0]).all() and (q[1] > p[1]).all()
    assert (q.sum(1) <= 1.0).all()
    unseen = torch.tensor([3, 3, 3, 3])
    torch.testing.assert_close(apply(table, p, unseen), p)
    with pytest.raises(ValueError):
        apply(table, p, -rank)
    with pytest.raises(ValueError):
        fit(p, rank, torch.ones_like(y))


def test_exploratory_preference_requires_all_three_improvements():
    from junqi.models.feint_calibration import prefer

    empty = (torch.zeros(110, 2), torch.zeros(110, 2))
    p = torch.tensor(
        [
            [0.2, 0.1, 0.5, 0.4],
            [0.3, 0.2, 0.6, 0.1],
            [0.2, 0.2, 0.3, 0.3],
            [0.2, 0.2, 0.3, 0.2],
        ]
    )
    assert prefer(empty, 3, p) == 3
    p[2:, 0] = 0
    assert prefer(empty, 3, p) == 0
