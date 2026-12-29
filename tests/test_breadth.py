from pathlib import Path
from random import Random

import pytest
import torch

from junqi.models import breadth, recapture, tempo
from junqi.models.contrast import worlds
from junqi.search.contrast import evaluate
from junqi.search.tree import Search, Simulation
from junqi.training.storage import records
from scripts import breadth_pairs
from scripts.fit_breadth import fit, metrics
from scripts.pursuit_pairs import load
from scripts.safe_replay import alternate, invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

EXP = Path(__file__).parents[1] / "experiments"
CASES = Path(__file__).with_name("recapture_cases.jsonl")


def test_probability_mass_is_independent_of_number_of_legal_moves():
    raw = torch.tensor([22.0, 23.0, 24.0, -1000.0])
    p = breadth.probabilities(raw, ([0, 1, 2], [3]), 0.6)
    assert p.sum().item() == pytest.approx(1)
    assert p[3].item() == pytest.approx(0.6)
    assert p[:3].sum().item() == pytest.approx(0.4)
    idx, w = breadth.shortlist(p, 2)
    assert idx == [3, 2]
    assert torch.allclose(w, p[idx] / p[idx].sum())


def test_fixed_budget_can_choose_two_replies_in_one_group():
    p = breadth.probabilities(torch.zeros(3), ([0, 2], [1]), 0.05)
    idx, w = breadth.shortlist(p, 2)
    assert idx == [0, 2]
    assert w.tolist() == [0.5, 0.5]
    idx, w = breadth.shortlist(p, 1)
    assert idx == [0] and w.item() == 1.0


@pytest.mark.parametrize("groups", [([0, 1], []), ([], [0, 1])])
def test_forced_group_has_no_cross_group_prior(groups):
    p = breadth.probabilities(torch.tensor([-2000.0, -2001.0]), groups, None)
    assert torch.allclose(p, torch.tensor([0.0, -1.0]).softmax(0))


def test_padding_does_not_contribute_to_group_context():
    net = breadth.Conditional()
    with torch.no_grad():
        net.head[-1].weight.fill_(0.2)
    legal = torch.tensor([[True, True, True, False], [True, True, False, False]])
    take = torch.tensor([[False, False, True, False], [True, True, False, False]])
    raw = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
    x = torch.zeros((2, 4, tempo.WIDTH))
    base = breadth.conditional_scores(x, raw, legal, take, net)
    x[:, 2:] = 1000.0
    raw[:, 2:] = 1000.0
    actual = breadth.conditional_scores(x, raw, legal, take, net)
    assert torch.equal(base[:, :2], actual[:, :2])
    assert torch.isneginf(actual[~legal]).all()
    assert torch.isfinite(actual[legal]).all()


def test_zero_initialization_and_refit_are_reproducible():
    model = breadth.Conditional()
    x = torch.zeros((4, 3, tempo.WIDTH))
    x[:, 1, 0] = 1.0
    raw = torch.zeros((4, 3))
    mask = torch.tensor([[True, True, False]] * 4)
    y = torch.ones(4, dtype=torch.long)
    data = [(x, raw, mask, y)]
    assert torch.equal(model(x, raw, mask), raw.masked_fill(~mask, -torch.inf))
    initial = metrics(model, data)
    epoch, a = fit(data, data, epochs=4)
    other, b = fit(data, data, epochs=4)
    assert epoch == other and all(torch.equal(a[k], b[k]) for k in a)
    model.load_state_dict(a)
    assert metrics(model, data)[0] < initial[0]


def test_invalid_breadth_checkpoint_is_rejected():
    for invalid in (
        None,
        {},
        {"mode": "prior", "state": {}},
        {"mode": "learned"},
        {"mode": "bad"},
        {"mode": "learned", "state": {}},
    ):
        with pytest.raises(ValueError):
            breadth.restore(invalid)
    weights = breadth.Conditional().state_dict()
    next(iter(weights.values())).fill_(torch.nan)
    with pytest.raises(ValueError):
        breadth.restore({"mode": "learned", "state": weights})


@pytest.fixture(scope="module")
def players():
    paths = [
        EXP / (name + ".pt") for name in ("061", "067", "068P", "068", "068S", "068J")
    ]
    if not all(p.is_file() for p in paths):
        pytest.skip("requires 068 experiment")
    breadth_pairs.setup(*paths[:4], None, *paths[4:])
    with pytest.raises(ValueError, match="reply breadth"):
        breadth_pairs.setup(*paths[:2], paths[3], paths[2])
    with pytest.raises(ValueError, match="averaged 067"):
        Search(dict(load(paths[0]), breadth068={"mode": "prior"}))
    return breadth_pairs.players


def test_alternate_attackers_cannot_change_reply_selection(players):
    case = next(records(CASES))
    v = observe(case["view"])
    model = players["learned"]
    _, b = next(worlds(model.search, v))
    s = Simulation(b, v.history)
    s.move(tuple(case["moves"][1]))
    u = s.decision()
    alternatives = {tuple(board): obs for board, obs in alternate(u, Random(68223))}
    assert len(alternatives) >= 2
    result = breadth.plans(model, [u])[u]
    for obs in list(alternatives.values())[:2]:
        assert u == obs and breadth.plans(model, [obs])[obs] == result
    moves, weights = result
    assert len(set(moves)) == 2 and set(moves) <= set(u.actions)
    assert 0 <= weights["average"] <= 1


def test_unchanged_world_count_and_preserved_second_delay_win(players):
    case = next(x for x in records(CASES) if x["case"] == "again")
    v = observe(case["view"])
    ms = list(map(tuple, case["moves"]))
    budget = []
    # Record the regression of 068 explicitly. The conservative variants must
    # keep the same world count even when they reject a proposed change.
    for name in ("average", "ranked", "learned", "guarded", "stable"):
        actor = players[name]
        rows, refs, sources = recapture.simulate(actor, v, ms, "paired063")
        budget.append([b is not None for _, b, _ in refs])
        x = recapture.combine(rows, refs, sources, "average")
        assert x.shape == (32, 15)
        assert torch.allclose(x[:, :8].reshape(-1, 4).sum(-1), torch.ones(64))
        actual = best(v, invariant(actor, v, Random(68121)))
        if name in ("learned", "guarded"):
            assert actual == ms[1]
        else:
            assert actual == ms[0]
    assert all(parts == budget[0] for parts in budget)


def test_guarded_keeps_the_checked_move_and_calibrated_group_weights():
    scores = torch.tensor([4.0, 3.0, 2.0, 1.0])
    groups = ([0, 1], [2, 3])
    p = breadth.probabilities(scores, groups, 0.02)
    assert breadth.shortlist(p, 2)[0] == [0, 1]
    idx, w = breadth.guarded(groups, [0, 3], 0.02, p, scores, True)
    assert idx == [0, 3] and w == {"average": 0.02, "challenge": 1.0}
    idx, w = breadth.guarded(
        groups, [0, 3], 0.8, torch.tensor([0.19, 0.01, 0.68, 0.12]), scores, False
    )
    assert idx == [2, 0]
    assert w["average"] == w["challenge"] == pytest.approx(0.2)


def test_sensitivity_deletes_matched_armies_and_keeps_the_two_candidates():
    x = torch.arange(32 * 15, dtype=torch.float32).reshape(32, 15)
    x[:16, 8] = 1.0
    x[16:, 8] = 0.0

    def value(samples):
        assert samples.shape == (16, 30, 15)
        for i, z in enumerate(samples):
            expected = x[torch.arange(32) % 16 != i]
            assert torch.equal(z, expected)
        return samples[:, :, 10].mean(1), None

    assert breadth.leave_pairs_out(value, x).shape == (16,)
    with pytest.raises(ValueError):
        breadth.leave_pairs_out(value, x.flip(0))


def test_guard_and_stability_guard_reject_distinct_failures(players):
    for case in records(CASES):
        if case["case"] not in ("rail", "again"):
            continue
        v = observe(case["view"])
        attack = tuple(case["moves"][0])
        stable = evaluate(players["stable"], v, attack)
        base = evaluate(players["guarded"], v, attack)
        assert base["gain"] == stable["gain"] and stable["gain"] > 0.04
        assert not stable["use"]
        if case["case"] == "rail":
            assert base["checks"] == stable["checks"] and base["checks"][0] < 0
        else:
            assert base["use"] and stable["checks"][0] > 0
            assert stable["checks"][1] < 0.04


def test_hanging_moves_can_be_the_only_verified_defences():
    from junqi.search.rescue import Defence

    saved = Path(__file__).with_name("breadth_cases.jsonl")
    case = next(c for c in records(saved) if c["case"] == "rescue")
    v = observe(case["view"])
    moves = set(map(tuple, case["moves"]))
    assert moves == {(54, j) for j in (34, 39, 44, 49)}
    d = Defence(v)
    assert moves == d.guard.hangs
    held = set(v.actions)
    for depth in range(1, 4):
        held &= d.check(v.actions, depth, True)
        held -= d.check(v.actions, depth, False)
    assert held == moves


def test_frozen_search_finds_the_remote_capture_missing_from_the_single_reply(players):
    from junqi.envs.game import rotate
    from scripts.check_draws import choose

    saved = Path(__file__).with_name("breadth_cases.jsonl")
    actor = players["guarded"]
    gains = {"20": 0.09358, "21": 0.05768, "22": 0.40030, "25": 0.04717, "26": 0.04323}
    cases = {r["case"]: r for r in records(saved)}
    for key, expected in gains.items():
        v = observe(cases[key]["view"])
        move = tuple(cases[key]["moves"][0])
        assert evaluate(actor, v, move)["gain"] == pytest.approx(expected, abs=1e-4)

    # Freeze the observed failure in 068S without storing the opponent's setup.
    case = cases["22"]
    v = observe(case["view"])
    views = []
    for _, b in worlds(actor.search, v):
        sim = Simulation(b, v.history)
        assert sim.decision() == v
        sim.move(tuple(case["moves"][1]))
        views.append(sim.decision())
    planned = breadth.plans(actor, list(dict.fromkeys(views)))
    replies = [choose(players["base"], u) for u in views]
    assert replies.count(rotate((52, 47), 1)) == 31
    for u, reply in zip(views, replies, strict=True):
        moves, _ = planned[u]
        assert len(moves) == 1 and reply not in moves
