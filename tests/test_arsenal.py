import json
from itertools import product
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.models.arsenal import Arsenal, marginals, partition, probability
from junqi.models.policy import load_actor
from junqi.models.pursuit import conditions, encode, estimate, mask, network
from junqi.search.arsenal import accept, risk
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.tree import Search, Simulation
from scripts.fit_arsenal import losses
from scripts.pursuit_examples import labels
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

HERE = Path(__file__).parent
CASE = json.loads((HERE / "arsenal_case.json").read_text())
OLD = json.loads((HERE / "pursuit_cases.json").read_text())


def test_inventory_equals_exhaustive_mixture_even_if_one_mode_has_tiny_mass():
    gen = torch.Generator().manual_seed(60001)
    w = torch.rand((1, 2, 7, 12), dtype=torch.double, generator=gen)
    w[..., 1:9] = 0
    w[..., 11] = 0
    w[:, 0, :, 10] *= 1e-6
    w[:, :, 0, 9] = 0
    gate = torch.tensor([[0.75, 0.25]], dtype=torch.double)
    q = torch.ones((3, 7, 12), dtype=torch.double)
    q[0, :3, 10] = 0
    q[1, :4, 9:] = 0
    q[2, 2, 9] = 0
    expected = torch.zeros(3, dtype=torch.double)
    for k in (0, 1):
        z = 0
        valid = torch.zeros_like(expected)
        for r in product((0, 9, 10), repeat=7):
            if r.count(9) != 2 or r.count(10) != 3:
                continue
            mass = w[0, k, range(7), r].prod()
            z += mass
            valid += mass * q[:, range(7), r].prod(-1)
        expected += gate[0, k] * valid / z
    p = probability(gate, w, q)
    independent = estimate(marginals(gate, w), q)
    assert torch.allclose(p, expected, rtol=1e-9, atol=1e-12)
    assert p[1] == 0 and independent[1] > 0
    assert p[2] == pytest.approx(independent[2].item())


def test_infeasible_stock_never_gets_a_probability():
    w = torch.ones(1, 1, 25, 12, dtype=torch.double)
    w[..., 9] = 0
    with pytest.raises(ValueError, match="empty"):
        probability(torch.ones(1, 1), w, torch.ones(1, 25, 12))


def test_public_bomb_trade_changes_referee_outcome_but_not_information():
    v = observe(CASE["view"])
    b = CASE["referee"] + CASE["view"]["own"]
    c = b.copy()
    c[0], c[8] = c[8], c[0]
    m = (5, 6)
    ev = Evidence(v.history)
    rule = conditions(v, ev, m)
    assert b[8] == -10 and c[8] == -11
    assert 10 not in rule[ev.at[8]] and 11 in rule[ev.at[8]]
    xs = []
    for board, expected in [(b, 0), (c, 1)]:
        sim = Simulation(board, v.history)
        assert sim.decision() == v
        xs.append(encode(Evidence(sim.decision().history), sim.decision()))
        assert labels(sim.game.get_global_state()[0], v, [m]) == [expected]
    assert xs[0] == xs[1]
    x = torch.tensor(xs, dtype=torch.float32)
    prior = network()(x).detach()
    model = Arsenal()
    query = torch.tensor([mask(rule)] * 2)
    gate, w = model(x, prior)
    probs = probability(gate, w, query)
    assert probs[0].item() == pytest.approx(probs[1].item())
    assert 0 < probs[0] < 1
    assert (partition(w) > 0).all()
    marginal = marginals(gate, w)
    assert torch.allclose(marginal.sum(-1), torch.ones_like(marginal[..., 0]))
    assert torch.allclose(marginal.sum(1)[:, 9:11], w.new_tensor([2, 3]))
    assert not torch.count_nonzero(marginal[x[:, :, :12] == 0])
    ranks = torch.tensor([[-a[t] - 1 for t in ORIGINS] for a in (b, c)])
    loss, *_ = losses(model, x, prior, ranks, query, w.new_tensor([0, 1]))
    loss.backward()
    assert all(t.grad.isfinite().all() for t in model.parameters())


def test_paired_downside_and_rare_failure_can_veto_high_confidence():
    assert risk([0.1, -0.4], [True, False], 0.99) < 0
    assert risk([0.2, -0.1], [True, False], 0.1) < 0
    assert risk([0.05, 0.05], [True, True], 0.95) == pytest.approx(0.05)
    assert not accept(0.99, [[0.4, 0.3], [-0.02, 0.3]])
    assert not accept(0.99, [])
    assert not accept(0.99, [[1, 1], []])
    assert accept(0.95, [[0.0, 0.0], [-0.003, 0.0]])
    assert not accept(0.7, [[0.0, 0.0], [-0.003, 0.0]])


def test_invalid_arsenal_cannot_activate_on_old_payload():
    payload = load(HERE.parent / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="arsenal"):
        Search(dict(payload, arsenal060=Arsenal().state_dict()))


def test_frozen_player_retains_winning_sacrifices_and_avoids_bomb_trade():
    path = HERE.parent / "experiments/060.pt"
    if not path.exists():
        pytest.skip("requires experimental 060 weights")
    actor = load_actor(path)
    rng = Random(60027)
    for event, move in [
        (CASE["view"], (52, 46)),
        (OLD["open"], (9, 8)),
        (OLD["race"], (9, 8)),
        (OLD["recapture"], (11, 10)),
        (OLD["exposed"], (11, 6)),
    ]:
        v = observe(event)
        assert best(v, invariant(actor, v, rng)) == move


def test_both_entrances_fit_the_entire_transcript_but_have_opposite_results():
    """060 scatter, batch 0, game 11. Freeze the view before consulting the labels."""
    row = json.loads((HERE / "arsenal_entrances.json").read_text())
    v = observe(row["view"])
    ev = Evidence(v.history)
    a = row["referee"] + row["view"]["own"]
    b = a.copy()
    b[0], b[6] = b[6], b[0]
    candidates = [(5, 0), (5, 6)]
    assert a[0] == -2 and a[6] == -11 and len(v.history) == 99
    for initial, expected in ((a, [1, 0]), (b, [0, 1])):
        sim = Simulation(initial, v.history)
        assert sim.decision() == v
        assert labels(sim.game.get_global_state()[0], v, candidates) == expected
        for m, ok in zip(candidates, expected, strict=True):
            rule = conditions(v, ev, m)
            assert all(-initial[t] in s for t, s in rule.items()) == ok


def test_compare_every_safe_route_even_if_the_favourite_fails_lookahead(monkeypatch):
    from types import SimpleNamespace

    from junqi.search import arsenal

    v = observe(OLD["race"])
    targets = arsenal.routes(v)
    preferred = (9, 4)
    second = (9, 8)
    original = (11, 7)
    assert {preferred, second}.issubset(targets)

    def chance(*args):
        return torch.tensor(
            [0.9 if m == preferred else 0.4 if m == second else 0.0 for m in targets]
        )

    checked = []

    def evaluate(actor, v, ev, pair, prior, query, p):
        checked.append(pair[1])
        value = 0.12 if pair[1] == second else -0.1
        return [[value, value], [value, value]]

    monkeypatch.setattr(arsenal, "probability", chance)
    monkeypatch.setattr(arsenal, "assess", evaluate)
    search = SimpleNamespace(pursuit=network(), arsenal=Arsenal())
    plan = arsenal.recommend(search, None, v, [float(m == original) for m in v.actions])
    assert set(checked) == {preferred, second}
    assert plan["use"] and plan["moves"] == [original, second]
