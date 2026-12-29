from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.models import recapture
from junqi.models.contrast import worlds
from junqi.search.contrast import evaluate
from junqi.search.tree import Search, Simulation
from junqi.training.storage import records
from scripts import recapture_pairs
from scripts.fit_recapture import fit
from scripts.pursuit_pairs import load
from scripts.safe_replay import alternate, invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

HERE = Path(__file__).parent
EXP = HERE.parent / "experiments"


def test_contact_requires_a_surviving_opponent_and_matching_destination():
    v = SimpleNamespace(
        history=[(1, 9, 4)], board=[0] * 60, actions=[(2, 4), (5, 6), (7, 4)]
    )
    assert recapture.groups(v) == ([0, 1, 2], [])
    v.board[4] = -13
    assert recapture.groups(v) == ([1], [0, 2])
    v.actions = [(2, 4), (7, 4)]
    # Even extreme padding cannot become a move.
    assert recapture.options(v, torch.tensor([1.0, 2.0, 100.0])) == ([1], None, False)
    v.history = []
    with pytest.raises(ValueError):
        recapture.groups(v)


def test_each_arm_has_unit_mass_and_each_world_stays_paired():
    rows = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0, 0.4, 0.8, 0.2],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.8],
        ]
    )
    refs = [(0, 1, {"average": 0.25, "challenge": 1.0}), (2, None, {})]
    expected = torch.tensor(
        [[0.0, 0.0, 0.25, 0.75, 1.0, 0.0, 0.0, 0.0, 1.0, 0.3, 0.2, 0.6, 0.4, 0.15, 0.8]]
    )
    actual = recapture.combine(rows, refs, [1], "average")
    assert torch.allclose(actual, expected)
    out = recapture.combine(rows, refs[::-1] + refs, [0, 1], "robust")
    assert torch.equal(out[1], actual[0])
    assert out[0, 8] == 0
    assert torch.equal(out[0, 9::2], actual[0, 10::2])
    pressure = recapture.combine(rows, refs, [1], "challenge")
    assert pressure[0, 2] == 1 and torch.equal(pressure[:, 9::2], torch.zeros(1, 3))


def test_refit_is_deterministic_and_does_not_change_random_stream():
    g = torch.Generator().manual_seed(2)
    x = torch.randn((42, recapture.WIDTH), generator=g)
    y = (x[:, 1] > 0).float()
    state = torch.get_rng_state()
    a, b = fit((x, y), (x, y), epochs=4)
    c, d = fit((x, y), (x, y), epochs=4)
    assert a == c and all(torch.equal(b[k], d[k]) for k in b)
    _, net = recapture.restore({"mode": "average", "state": b})
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    assert torch.equal(torch.get_rng_state(), state)


def test_invalid_configs_rejected():
    weights = recapture.Recapture().state_dict()
    weights["adjust.0.weight"][0, 1] = float("nan")
    for p in (
        None,
        {},
        {"mode": "foo"},
        {"mode": "majority"},
        {"mode": "average", "state": weights},
        {"mode": "prior", "state": {}},
        {"mode": "robust", "state": {}},
    ):
        with pytest.raises(ValueError):
            recapture.restore(p)


@pytest.fixture(scope="module")
def actors():
    paths = [EXP / (k + ".pt") for k in ("061", "066", "067P", "067H", "067", "067R")]
    if not all(p.is_file() for p in paths):
        pytest.skip("requires 067 experiment")
    recapture_pairs.setup(*paths[:-1], None, paths[-1])
    with pytest.raises(ValueError, match="learned 066"):
        Search(dict(load(paths[0]), recapture067={"mode": "prior"}))
    with pytest.raises(ValueError, match="reply selection"):
        recapture_pairs.setup(*paths[:2], paths[3], paths[2], paths[4], None)
    return recapture_pairs.players


def test_defender_observation_and_known_engineer(actors):
    case = next(records(HERE / "recapture_cases.jsonl"))
    v = observe(case["view"])
    model = actors["robust"]
    _, b = next(worlds(model.search, v))
    sim = Simulation(b, v.history)
    sim.move(tuple(case["moves"][1]))
    u = sim.decision()
    variants = {tuple(b): o for b, o in alternate(u, Random(671))}
    assert len(variants) >= 2
    _, net = model.search.recapture
    plans = recapture.plans(model, [u], net)
    for obs in list(variants.values())[:2]:
        assert obs == u and recapture.plans(model, [obs], net) == plans
    moves, rates = plans[u]
    assert moves[1][1] == u.history[-1][2]
    assert rates["average"] < 0.5 and rates["challenge"] == 1.0


def test_rail_response_and_second_delay_are_separate_failure_modes(actors):
    outcomes = {}
    for case in records(HERE / "recapture_cases.jsonl"):
        v = observe(case["view"])
        ms = list(map(tuple, case["moves"]))
        orig = evaluate(actors["original"], v, ms[0])
        robust = evaluate(actors["robust"], v, ms[0])
        assert orig["use"] and robust["moves"] == ms
        if case["case"] == "rail":
            assert robust["gain"] > 0.04 and robust["checks"][0] < 0
            assert best(v, invariant(actors["robust"], v, Random(6782))) == ms[0]
        if case["case"] == "again":
            assert robust["gain"] < 0.04
        outcomes[case["case"]] = robust["use"]
    assert outcomes["delay"] and not outcomes["rail"] and not outcomes["again"]
