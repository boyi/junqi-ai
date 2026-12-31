"""Schema, calibration and permutation tests for the commander location head."""

import numpy as np
import pytest
import torch

from junqi.models.commander import WIDTH
from junqi.models.locator import Locator, load, predict, prior
from junqi.search.commander import revise
from scripts.fit_locator import data, objective


def inputs():
    x = torch.zeros((2, 25, WIDTH))
    x[:, 3:6, 0] = 1
    x[:, 3:6, 1] = torch.tensor([0.2, 0.3, 0.4])
    return x


@pytest.mark.parametrize("scale", [False, True])
def test_mask_and_gradients(scale):
    model = Locator(scale)
    x = inputs()
    key = torch.zeros((2, 10), dtype=torch.long)
    key[:, 7] = 3
    key[:, 9] = torch.tensor([3, 5])
    assert torch.equal(model(x), prior(x))
    loss = objective(model(x), key)
    loss.backward()
    assert all(torch.isfinite(w.grad).all() for w in model.parameters())
    p = predict([model], x)
    torch.testing.assert_close(p.sum(1), torch.ones(2))
    assert (p[x[:, :, 0] == 0] == 0).all()
    assert p[0, 3] == pytest.approx(0.2 / 0.9)


def test_one_commander_with_multiple_possible_origins():
    x = inputs()
    net = Locator()
    with torch.no_grad():
        net.adjust[-1].weight.fill_(0.2)
    perm = torch.randperm(25)
    torch.testing.assert_close(predict([net], x)[:, perm], predict([net], x[:, perm]))
    x[:, 4:6, 0] = 0
    assert (predict([net], x)[:, 3] == 1).all()


@pytest.mark.parametrize("bad", ["nan", "empty", "fractional", "negative", "shape"])
def test_invalid_support(bad):
    x = inputs()
    if bad == "empty":
        x[1, :, 0] = 0
    if bad == "nan":
        x[0, 0, -1] = float("nan")
    if bad == "fractional":
        x[0, 1, 0] = 0.4
    if bad == "negative":
        x[0, 4, 1] = -1
    if bad == "shape":
        x = x[:, :-1]
    with pytest.raises(ValueError, match="support"):
        predict([Locator()], x)


def test_revise_preserves_noncommander_ratios_and_input():
    raw = torch.zeros(25, 12)
    raw[:, 0] = 0.25
    raw[:, 1] = 0.75
    raw[:2] *= 0.5
    raw[:2, 8] = 0.5
    copy = raw.clone()
    odds = torch.zeros(25)
    odds[:2] = torch.tensor([0.7, 0.3])
    projected = revise(raw, odds)
    assert torch.equal(copy, raw)
    assert torch.equal(projected[:, 8], odds)
    torch.testing.assert_close(projected[:, 0] * 3, projected[:, 1])
    torch.testing.assert_close(projected.sum(1), torch.ones(25))
    with pytest.raises(ValueError):
        revise(raw, odds.roll(1))
    with pytest.raises(ValueError):
        revise(raw, odds / 2)


def test_load_rejects_nonfinite_state_and_preserves_rng(tmp_path):
    models = {"track": [Locator().state_dict()], "scale": [Locator(True).state_dict()]}
    path = tmp_path / "loc.pt"
    torch.save({"width": WIDTH, "models": models}, path)
    before = torch.get_rng_state()
    restored = load(path)
    assert torch.equal(torch.get_rng_state(), before)
    assert set(restored) == set(models) and not restored["track"][0].training
    models["track"][0]["power"].fill_(float("inf"))
    torch.save({"width": WIDTH, "models": models}, path)
    with pytest.raises(ValueError):
        load(path)


def test_training_examples_stay_in_their_layout(tmp_path):
    key = np.array([[0, 0, 1, 4, 6, 7, 5, 3, 9, 3], [1, 1, 0, 5, 4, 6, 8, 4, 8, 5]])
    f = tmp_path / "toy.npz"

    def save():
        np.savez(
            f,
            key=key,
            x=inputs().numpy(),
            base=np.array([0.4, 0.2]),
            groups=2,
            offers=False,
        )

    save()
    assert data(f, 0, 1)[0][:, 9].tolist() == [3]
    assert data(f, 1, None)[0][:, 9].tolist() == [5]
    with pytest.raises(ValueError):
        data(f, 2, 2)
    key[1, 9] = 4
    save()
    with pytest.raises(ValueError, match="labels"):
        data(f, 1, 2)
