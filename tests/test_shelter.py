"""Conditional threats, visible decisions and paired training safeguards."""

from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import rotate
from junqi.models.shelter import WIDTH, fit, gain, vulnerable
from junqi.search import shelter
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Search, Simulation
from junqi.training.storage import records
from scripts import shelter_pairs
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

DIR = Path(__file__).parents[1] / "experiments"


def position(turn=60):
    masked = next(
        r
        for r in records(Path(__file__).with_name("staging_cases.jsonl"))
        if r["case"] == "flag"
    )
    d = Defence(observe(masked["view"]))
    if turn == 82:
        return d, tuple(masked["original"])
    return d.past((82 - turn) // 2)


def twins(v):
    ev = Evidence(v.history)
    roles = Sampler(ev, [[1.0] * 12 for _ in ORIGINS]).draw(
        Random(717), fixed={6: 5, 14: 1}
    )
    a = opening(v)
    for x, r in roles.items():
        a[x] = -r
    b = a.copy()
    b[6], b[14] = b[14], b[6]
    for board in (a, b):
        assert Simulation(board, v.history).decision() == v
    return a, b


@pytest.mark.parametrize(("turn", "count"), [(60, 7), (62, 4)])
def test_conditional_loss_respects_the_other_pieces_and_original_proof(turn, count):
    d, m = position(turn)
    before = d.masks.copy()
    depth, held, conditions = shelter.candidates(d.v, m)
    assert depth == 3 and len(held) == count and conditions == {6: [1]}
    assert shelter.threats(d, m, 2) == {6: [1]}
    assert d.masks == before
    assert not d.check([m], depth, False)
    assert d.check(held, depth, True) == set(held)
    assert (11, 5) in held and (9, 39) in held
    assert shelter.candidates(d.v, (11, 5)) is None


@pytest.mark.parametrize(("turn", "remaining"), [(60, 22), (62, 12)])
def test_public_rail_turn_beats_every_legal_reply(turn, remaining):
    d, m = position(turn)
    v = d.v
    for i, b in enumerate(twins(v)):
        for move in (m, (11, 5), (9, 39), (11, 10)):
            s = Simulation(b, v.history)
            s.move(move)
            raid = rotate((6, 53), 1)
            assert (raid in s.decision().actions) == (i == 1 and move == m)
            if i == 1 and move == m:
                s.move(raid)
                follow = s.decision()
                proof = Defence(follow)
                assert proof.guard.known[53] == {1}
                assert len(follow.actions) == remaining
                assert proof.check(follow.actions, 1, False) == set(follow.actions)


def test_shorter_defence_does_not_claim_three_turns():
    d, m = position(64)
    depth, held, _ = shelter.candidates(d.v, m)
    assert depth == 2
    assert not d.check(held, 3, True)
    assert d.check(held, 2, True) == set(held)
    late, move = position(82)
    assert shelter.candidates(late.v, move) is None


def test_no_intervention_with_no_alternative_or_near_draw():
    d, m = position()
    for v in (replace(d.v, actions=(m,)), replace(d.v, quiet=66)):
        assert not shelter.exposed(v)
        assert shelter.candidates(v, m) is None


def test_rank_union_uses_original_tokens_and_counts_once():
    a = [0] * 60
    a[8], a[27] = -1, -4
    cells = {42: 8, 48: 27}
    danger = [(42, [1]), (48, [3, 4])]
    assert vulnerable(cells, danger, a) is True
    a[8] = -2
    assert vulnerable(cells, danger, a) is True
    a[27] = -5
    assert vulnerable(cells, danger, a) is False


def test_ridge_has_unpenalized_intercept_and_stable_constant_columns():
    x = torch.zeros(6, WIDTH)
    x[:, 0] = torch.tensor([-1.0, -1.0, 0.0, 0.0, 1.0, 1.0])
    y = x[:, 0] * 0.5 + 0.2
    w = fit(x, y, 8)
    assert w.shape == (WIDTH + 1,) and torch.isfinite(w).all()
    assert gain(x, w).mean().item() == pytest.approx(0.2)
    assert gain(x, w)[-1] > gain(x, w)[0]
    assert torch.allclose(
        gain(x, fit(x, y, 32)), gain(x, fit(x.flip(0), y.flip(0), 32))
    )
    with pytest.raises(ValueError):
        fit(x, y, 0)


def test_three_policies_use_the_same_input_with_different_decisions():
    x = torch.zeros(WIDTH)
    x[0:2] = torch.tensor([0.25, 0.1875])
    x[2:5] = 0.07
    assert not shelter.select("risk", x, None)
    assert shelter.select("short", x, None)
    x[1] = 0.25
    assert shelter.select("risk", x, None)
    weights = torch.zeros(WIDTH + 1)
    assert not shelter.select("learned", x, weights)
    weights[-1] = 0.06
    assert shelter.select("learned", x, weights)


def test_invalid_policy_or_nonfinite_coefficients_are_rejected():
    for spec in (
        {"mode": "other"},
        {"mode": "short", "weights": None},
        {"mode": "learned", "weights": torch.zeros(WIDTH)},
        {"mode": "learned", "weights": torch.full((WIDTH + 1,), float("nan"))},
    ):
        with pytest.raises(ValueError):
            shelter.restore(spec)


def test_missing_samples_restore_the_entire_original_distribution(monkeypatch):
    d, m = position()
    v = d.v
    p = [float(x == m) for x in v.actions]

    def fail(*args, **kwargs):
        raise ArithmeticError

    import junqi.models.shelter as net

    monkeypatch.setattr(net, "features", fail)
    assert shelter.reconsider(SimpleNamespace(), v, p, p) is p


@pytest.fixture(scope="module")
def actors():
    path = DIR / "models"
    if not (DIR / "061.pt").exists() or not all(
        (path / (tag + ".pt")).exists() for tag in shelter_pairs.VERSIONS.values()
    ):
        pytest.skip("requires the 071 experiment weights")
    shelter_pairs.setup(DIR / "061.pt", path)
    return shelter_pairs.players


def test_experiment_rejects_stacked_search_changes(actors):
    payload = load(DIR / "061.pt")
    for tag, value in (("threats069", "defence"), ("staging070", {"mode": "withdraw"})):
        with pytest.raises(ValueError, match="shelter requires"):
            Search({**payload, tag: value, "shelter071": {"mode": "short"}})


@pytest.mark.parametrize("turn", [60, 62])
def test_policy_and_counterfactuals_are_invariant_to_private_rank_exchange(
    actors, turn
):
    d, m = position(turn)
    v = d.v
    xs = []
    for name, a in actors.items():
        distribution = invariant(a, v, Random(711))
        for b in twins(v):
            assert probabilities(a, Simulation(b, v.history).decision()) == distribution
        if name == "base":
            assert best(v, distribution) == m
            continue
        z = shelter.evaluate(a, v, m, neural_prior(a, v))
        assert z["moves"] == [m, (11, 5)]
        assert best(v, distribution) == z["moves"][int(z["use"])]
        xs.append(z["inputs"])
    assert xs[0] == xs[1] == xs[2]


@pytest.mark.parametrize(("index", "use_short"), [(0, True), (1, False)])
def test_rail_block_and_costly_retreat(actors, index, use_short):
    row = list(records(Path(__file__).with_name("shelter_cases.jsonl")))[index]
    assert set(row["view"]) == {"own", "first", "events"}
    v = observe(row["view"])
    move, alternative = map(tuple, row["moves"])
    d = Defence(v)
    depth, held, conditions = shelter.candidates(v, move)
    assert alternative in held and d.check([alternative], depth, True)
    assert not d.check([move], depth, True)
    if index == 0:
        assert conditions == {7: [1]} and alternative == (27, 25)
    for name, expected in (
        ("base", move),
        ("risk", alternative),
        ("short", alternative if use_short else move),
    ):
        assert best(v, invariant(actors[name], v, Random(71004))) == expected
