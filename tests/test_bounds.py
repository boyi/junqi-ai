from pathlib import Path
from random import Random

import pytest
import torch

from junqi.models import bounds
from junqi.models.contrast import ContrastValue, rollout
from junqi.search.contrast import evaluate
from junqi.search.tree import Search
from junqi.training.storage import records
from scripts import bounds_data, bounds_pairs
from scripts.fit_bounds import fit
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

HERE = Path(__file__).parent
EXP = HERE.parent / "experiments"


def inputs():
    rng = torch.Generator().manual_seed(6602)
    x = torch.rand(12, 32, 15, generator=rng)
    x[:, :, :8] = torch.nn.functional.one_hot(
        torch.randint(4, (12, 32, 2), generator=rng), 4
    ).flatten(2)
    x[:, :, 8] = torch.arange(32) % 2
    return x


def test_order_changes_sign_only_and_sample_order_does_not_matter():
    x = inputs()
    parent = ContrastValue()
    model = bounds.Mixture()
    with torch.no_grad():
        parent.mass.weight.copy_(torch.arange(9) / 5)
        model.logits.weight.copy_(torch.sin(torch.arange(96).reshape(4, 24)))
    net = bounds.BoundedValue(parent, "mixture", model)
    flip = bounds.reverse(x)
    assert torch.equal(bounds.reverse(flip), x)
    assert torch.equal(x[..., 8], flip[..., 8])
    d, z = bounds.evidence(parent, x)
    r, context = bounds.evidence(parent, flip)
    assert torch.equal(d, -r) and torch.equal(z, context)
    gain, battle = net(x)
    assert torch.equal(gain, -net(flip)[0])
    assert torch.equal(battle, parent(x)[1])
    assert torch.allclose(gain, net(x.roll(7, dims=1))[0], atol=1e-6)
    assert torch.allclose(gain[:1], net(x[:1])[0], atol=1e-6)
    for estimate in (parent.components(x)[0], -parent.components(flip)[0]):
        assert (gain >= estimate.amin(-1).clamp_max(0) - 1e-6).all()
        assert (gain <= estimate.amax(-1).clamp_min(0) + 1e-6).all()


def test_conflicting_weights_make_the_model_abstain():
    x = inputs()[:1]
    x[..., :8] = 0
    x[..., 0] = 1
    x[..., 4] = 1
    x[:, :16, :2] = torch.tensor([0, 1])
    x[:, 16:, 4:6] = torch.tensor([0, 1])
    x[:, :16, 9:] = torch.tensor([0, 1] * 3)
    x[:, 16:, 9:] = torch.tensor([1, 0] * 3)
    parent = ContrastValue()
    with torch.no_grad():
        parent.mass.weight[0, 1] = 3
    assert (parent(x)[0] > 0).all() and (parent(bounds.reverse(x))[0] > 0).all()
    assert not bounds.evidence(parent, x)[0].any()


def test_large_combat_bonus_cannot_reverse_unanimous_negative_estimates():
    parent = ContrastValue()
    with torch.no_grad():
        parent.correction.bias.fill_(0.2)
    x = inputs()
    x[..., 9:] = torch.tensor([0.56, 0.54, 0.62, 0.58, 0.41, 0.33])
    assert (parent(x)[0] > 0.04).all()
    for mode in ("plain", "limit", "mixture"):
        weights = {"mode": mode}
        if mode == "mixture":
            weights["state"] = bounds.Mixture().state_dict()
        net = bounds.restore(parent, weights)
        values = net(x)[0]
        assert (values <= 0).all() and (values >= -0.081).all()
    x[..., 9:] = 0.5
    assert not net(x)[0].any()


def test_invalid_bounds_and_repeated_boards_rejected():
    parent = ContrastValue()
    state = bounds.Mixture().state_dict()
    state["logits.weight"][0, 2] = float("nan")
    for params in (
        None,
        {},
        {"mode": "other"},
        {"mode": "plain", "state": {}},
        {"mode": "mixture"},
        {"mode": "mixture", "state": state},
    ):
        with pytest.raises(ValueError):
            bounds.restore(parent, params)
    b = tuple(range(60))
    for other in (b, bounds_data.mirror(b), tuple(-x for x in b[::-1])):
        with pytest.raises(ValueError, match="reused"):
            list(
                bounds_data.unique(
                    [({"initial": board},) for board in (b, other)], set()
                )
            )


def test_fit_is_reproducible_and_parent_is_frozen():
    x = inputs()
    target = torch.linspace(-1, 1, len(x))
    parent = ContrastValue()
    a, b = (x[:8], target[:8]), (x[8:], target[8:])
    i, first = fit(parent, a, b, epochs=5)
    j, second = fit(parent, a, b, epochs=5)
    assert i == j and all(torch.equal(first[k], second[k]) for k in first)
    assert all(p.grad is None for p in parent.parameters())


@pytest.mark.skipif(not (EXP / "066.pt").is_file(), reason="requires 066 weights")
def test_matching_ablation_and_hidden_world_regression():
    paths = [EXP / (k + ".pt") for k in ("061", "065S", "066N", "066B", "066")]
    bounds_pairs.setup(*paths, None)
    players = bounds_pairs.players
    with pytest.raises(ValueError, match="comparison"):
        bounds_pairs.setup(*paths[:2], paths[3], paths[2], paths[4], None)
    with pytest.raises(ValueError, match="065S"):
        Search(dict(load(EXP / "065.pt"), bounds066={"mode": "plain"}))
    for row in records(HERE / "bounds_cases.jsonl"):
        v = observe(row["view"])
        ms = list(map(tuple, row["moves"]))
        x = rollout(players["spatial"], v, ms)
        parent = players["spatial"].search.contrast
        d, _ = parent.components(x[None])
        checks = {}
        for name in bounds_pairs.DUELS:
            actor = players[name]
            result = evaluate(actor, v, ms[0])
            assert result["moves"] == ms
            assert result["gain"] == actor.search.contrast(x[None])[0].item()
            checks[name] = result["use"]
            if row["case"] == 147:
                chosen = best(v, invariant(actor, v, Random(66147)))
                assert chosen == ms[int(result["use"])]
        if row["case"] == 147:
            assert (d < 0).all() and checks.pop("spatial")
            assert not any(checks.values())
