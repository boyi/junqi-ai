"""Regressions from masked 061 observations. No enemy army in the fixtures."""

import json
from copy import deepcopy
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.conversion import Conversion
from junqi.models.policy import load_actor
from junqi.models.swing import WIDTH, Swing, design, restore
from junqi.search.draw_confirmation import confirm, forecast
from junqi.search.sampling import opening
from junqi.search.swing import alternatives, expendable, select
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.fit_swing import labels
from scripts.paired_endings import branches, prefixes
from scripts.safe_replay import alternate, invariant
from scripts.swing_pairs import build, candidate
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def view(name):
    file = name if name.endswith("_case") else "deadline_cases"
    data = json.loads(Path(__file__).with_name(file + ".json").read_text())
    row = data[name] if file != name else data
    assert set(row) == {"own", "first", "events"}
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])


@pytest.fixture(scope="module")
def actor():
    if not (ROOT / "061.pt").exists():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    return load_actor(ROOT / "061.pt")


def test_public_clock_resets_after_contact():
    step = [0, 1, 2, 0]
    r = {"events": [step] * 24 + [[0, 1, 2, 1]] + [step] * 70}
    assert list(prefixes(r)) == [12, 24, 37, 49, 73, 93, 94]
    assert list(prefixes({"events": r["events"][:37]})) == [12, 24]


def test_damage_to_network_rejected():
    weights = Swing().state_dict()
    assert not restore(weights).training
    for scale in [
        torch.full((WIDTH,), float("nan")),
        torch.zeros(WIDTH),
        torch.ones(WIDTH + 1),
        torch.ones(WIDTH).double(),
    ]:
        with pytest.raises(ValueError):
            restore(dict(weights, scale=scale))
    with pytest.raises(ValueError):
        restore({})


def test_sacrifice_requires_a_spare_and_a_stronger_piece():
    v = view("up464")
    m = (42, 43)
    assert expendable(v, m, 2)
    assert not expendable(v, m, 1)
    assert not expendable(view("loss_floor_case"), (5, 0), 8)
    assert not expendable(view("secure_case"), (0, 1), 9)
    with patch("junqi.search.swing.alternatives", side_effect=AssertionError):
        assert select(None, SimpleNamespace(quiet=24), m, None) == m


def test_respect_both_distributions_and_own_loss_branch():
    v = view("up464")
    old, attack = (34, 9), (42, 43)

    class Stub:
        def __init__(self, estimates):
            self.estimates = estimates

        def estimate(self, x, y):
            return torch.tensor([self.estimates])

        def __call__(self, x):
            return torch.tensor(-0.1)

    for estimates, risk, expected in [
        ([0.08, 0.04], [0.2, 0.1], old),
        ([0.04, 0.08], [0.2, 0.1], old),
        ([0.08, 0.08], [0.2, 0.1], attack),
        ([0.08, 0.08], [0.5, 0.1], old),
        ([0.08, 0.08], [0.1, 0.5], old),
    ]:
        search = SimpleNamespace(swing=Stub(estimates))
        mass = torch.zeros(1, 2, 3)
        mass[0, :, 1] = torch.tensor(risk)
        mass[0, :, 0] = 1 - mass[0, :, 1]
        with (
            patch("junqi.search.swing.alternatives", return_value=[old, attack]),
            patch(
                "junqi.search.swing.design",
                return_value=(torch.zeros(1, 3, WIDTH), mass),
            ),
        ):
            assert select(search, v, old, []) == expected


def test_masked_design_and_reference_are_unchanged(actor):
    v = view("up464")
    quiet, *contacts = alternatives(v, (34, 9), neural_prior(actor, v))
    x, p = design(actor.search, v, quiet, contacts)
    assert x.shape == (2, 3, WIDTH) and p.shape == (2, 2, 3)
    assert torch.allclose(p.sum(2), torch.ones(2, 2))
    assert torch.all(p[0] > 0)
    seen = set()
    for b, u in alternate(v, Random(7913)):
        y, q = design(actor.search, u, quiet, contacts)
        assert v == u and torch.equal(x, y) and torch.equal(p, q)
        seen.add(tuple(b))
        if len(seen) == 2:
            break
    assert len(seen) == 2
    for bad, ms in [
        (contacts[0], contacts),
        (quiet, []),
        (quiet, [quiet]),
        (quiet, contacts * 2),
    ]:
        with pytest.raises(ValueError):
            design(actor.search, v, bad, ms)


def test_same_army_for_quiet_and_assault_and_replay_every_label(actor):
    v = view("up464")
    b, _ = next(alternate(v, Random(7913)))
    moves = [(34, 9), (48, 43)]
    arms = branches(actor, v, b, moves)
    assert arms[0]["army"] == b and len(arms) == 3
    for arm in arms:
        y = labels(v, arm["army"], moves, arm)
        assert y.shape == (1, 3)
        quiet, attack = arm["lines"]
        assert y[0, 1] == attack["score"] - quiet["score"]
        assert y[0, 2] == attack["score"] - 0.5
    broken = deepcopy(arms[0])
    broken["lines"][1]["score"] = 2
    with pytest.raises(ValueError):
        labels(v, b, moves, broken)
    with pytest.raises(ValueError, match="army"):
        labels(v, [], moves, arms[0])


def test_parent_and_search_do_not_expose_the_enemy(actor, tmp_path):
    base = ROOT / "061.pt"
    folder = ROOT / "net"
    trained = (folder / "relative.pt").exists() and (folder / "absolute.pt").exists()
    if not trained:
        folder = tmp_path
        for name in ("relative", "absolute"):
            torch.save(Swing().state_dict(), folder / (name + ".pt"))
    path, other = tmp_path / "079.pt", tmp_path / "079A.pt"
    build(base, folder, path, other)
    with pytest.raises(FileExistsError):
        build(base, folder, path, other)
    with pytest.raises(ValueError, match="parent"):
        candidate(path, folder / "relative.pt")
    with pytest.raises(ValueError, match="paired search"):
        Search(dict(load(path), conversion078=Conversion().state_dict()))
    a, b = map(load_actor, (path, other))
    v = view("loss_floor_case")
    start = reconstruct(opening(v), 0, 0, [])
    assert probabilities(a, start) == probabilities(actor, start)
    for model in (a, b):
        assert best(v, invariant(model, v, Random(797))) == (25, 10)
    if trained:
        for key, relative, absolute in [
            ("up464", (42, 43), (48, 43)),
            ("secure_case", (0, 1), (11, 12)),
            ("pass", (20, 5), (20, 5)),
            ("close", (46, 52), (46, 52)),
        ]:
            v = view(key)
            assert best(v, invariant(a, v, Random(7941))) == relative
            assert best(v, invariant(b, v, Random(7941))) == absolute


@pytest.mark.parametrize(
    ("scores", "risk"),
    [([0.55, 0.55], True), ([0.54, 0.90], False), ([0.90, 0.54], False), (None, False)],
)
def test_confirm_only_if_both_sources_support_the_gamble(scores, risk):
    v = view("swing_case")
    quiet = [float(m == (19, 18)) for m in v.actions]
    attack = [float(m == (24, 54)) for m in v.actions]
    assert v.quiet == 69
    with patch("junqi.search.draw_confirmation.forecast", return_value=scores) as mock:
        assert confirm(None, v, quiet, attack) == (attack if risk else quiet)
        mock.assert_called_once_with(None, v, (24, 54))
        assert confirm(None, v, attack, quiet) == quiet
        assert mock.call_count == 1


def test_failed_or_incomplete_quota_batch_does_not_authorize_attack():
    v = view("swing_case")
    with patch("junqi.search.draw_confirmation.worlds", side_effect=ArithmeticError):
        assert forecast(SimpleNamespace(search=None), v, (24, 54)) is None
    with (
        patch("junqi.search.draw_confirmation.worlds", return_value=[]),
        pytest.raises(ValueError, match="incomplete"),
    ):
        forecast(SimpleNamespace(search=None), v, (24, 54))


def test_swing_confirmation_case(actor, tmp_path):
    with pytest.raises(ValueError, match="confirmation"):
        Search(dict(load(ROOT / "061.pt"), confirm_draw079=True))
    data = ROOT / "net" / "relative.pt"
    if not data.exists():
        pytest.skip("requires trained swing parameters")
    payload = candidate(ROOT / "061.pt", data)
    for bad in (1, False, "true"):
        with pytest.raises(ValueError, match="confirmation"):
            Search(dict(payload, confirm_draw079=bad))
    model = tmp_path / "checked.pt"
    torch.save(dict(payload, confirm_draw079=True), model)
    v = view("swing_case")
    a = load_actor(model)
    assert best(v, probabilities(actor, v)) == (19, 18)
    assert select(a.search, v, (19, 18), neural_prior(a, v)) == (24, 54)
    assert best(v, invariant(a, v, Random(79437))) == (19, 18)
    assert best(view("up464"), probabilities(a, view("up464"))) == (42, 43)
