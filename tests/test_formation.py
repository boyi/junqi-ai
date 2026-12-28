"""Public prefixes and alternate hidden armies for the rear-formation search."""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import deal, reconstruct
from junqi.models.formation import (
    MIRROR,
    STATIC,
    WIDTH,
    Formation,
    distribution,
    features,
    opportunities,
    restore,
)
from junqi.models.policy import load_actor
from junqi.search import rear
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.joint import LAYOUTS, MINES, SHIELD
from junqi.search.posterior import domains, layouts
from junqi.search.tree import Search, Simulation
from junqi.training.games import Table, play
from scripts.build_verified import build
from scripts.formation_examples import batch, label
from scripts.formation_twins import swap_mine
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

CASES = json.loads(Path(__file__).with_name("formation_cases.json").read_text())
ROOT = Path(__file__).parents[1]


def test_opportunities_do_not_need_the_referees_board():
    row = CASES[2]["view"]
    v = observe(row)
    assert opportunities(v)[5] == [14, 14, 39, 9, 1, 1, 0, 1, 0]

    def flip(k):
        return 59 - k if k >= 0 else k

    other = reconstruct(
        row["own"][::-1] + [0] * 30,
        1,
        1 - row["first"],
        [
            [1 - p, flip(i), flip(j), k, flip(b), flip(a)]
            for p, i, j, k, a, b in row["events"]
        ],
    )
    assert v == other
    assert features(v, Evidence(v.history)) == features(other, Evidence(other.history))
    with pytest.raises(ValueError, match="public events"):
        observe(dict(row, enemy=[1] * 30))


def test_reflection_and_no_pass_control():
    h = torch.randn(3, 10, WIDTH)
    weights = torch.ones(3, len(LAYOUTS), dtype=torch.bool)
    net = Formation()
    ids = [
        LAYOUTS.index((MIRROR[f], *sorted(MIRROR[a] for a in mines)))
        for f, *mines in LAYOUTS
    ]
    torch.testing.assert_close(net(h, weights), net(h[:, MIRROR], weights)[:, ids])
    changed = h.clone()
    changed[:, :, STATIC:] += 1
    control = restore(Formation(static=True).state_dict())
    assert torch.equal(control(h, weights), control(changed, weights))
    assert not torch.equal(net(h, weights), net(changed, weights))


def test_joint_sample_preserves_every_choice_and_the_inventory():
    v = observe(CASES[2]["view"])
    torch.manual_seed(7)
    ev = Evidence(v.history)
    model = Formation()
    q = distribution(model, v, ev)
    assert 0 < q.count_nonzero() == len(layouts(domains(ev))) < len(LAYOUTS)
    probs = q * (1 + 2 * SHIELD)
    probs /= probs.sum()
    pred = [[1 / 12] * 12 for _ in ev.options]
    draws = list(rear.armies(v, ev, pred, probs, 5))
    assert draws == list(rear.armies(v, ev, pred, probs, 5))
    assert len(draws) == rear.WORLDS
    expected = float(probs @ MINES[:, 5].double()) * rear.WORLDS
    assert abs(sum(b[5] == -11 for b in draws) - expected) <= 1
    for board in draws:
        assert sorted(board[:30]) == sorted(-r for r in board[30:])
        assert q[label(board, 0)] > 0
        assert Simulation(board, v.history).decision() == v
    twin = swap_mine(draws[0], v, 5)
    assert twin is not None
    assert (twin[5] == -11) != (draws[0][5] == -11)
    assert sum(a != b for a, b in zip(twin, draws[0], strict=True)) == 2
    other = Simulation(twin, v.history).decision()
    assert torch.equal(distribution(model, other, Evidence(other.history)), q)
    with pytest.raises(ValueError, match="stationary"):
        swap_mine(draws[0], v, 30)


def test_known_flag_and_forced_responses_are_never_overridden():
    v = observe(CASES[1]["view"])
    first = tuple(CASES[1]["moves"][0])
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    dist = [float(a == first) for a in v.actions]
    guard.forced = {first}
    assert rear.reconsider(None, v, ev, [], guard, dist, dist) is dist
    guard.forced = set()
    guard.danger = {1}
    assert rear.reconsider(None, v, ev, [], guard, dist, dist) is dist
    guard.danger = set()
    guard.known[first[1]] = {12}
    assert rear.reconsider(None, v, ev, [], guard, dist, dist) is dist
    tie = [1.0] * len(v.actions)
    assert rear.reconsider(None, v, ev, [], guard, tie, dist) is tie


@pytest.mark.parametrize(
    "delta", [None, (0.05, -0.01), (0, 0.03), (0.005, 0.005), (0.02, 0.03)]
)
def test_must_improve_both_horizons(delta, monkeypatch):
    v = observe(CASES[2]["view"])
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    first, second = map(tuple, CASES[2]["moves"][:2])
    dist = [float(a == first) for a in v.actions]
    assert rear.proposals(v, first, guard, dist, dist) == second
    monkeypatch.setattr(
        rear, "distribution", lambda *args: MINES[:, 5].double().clone()
    )
    monkeypatch.setattr(rear, "gains", lambda *args: delta)
    fake = SimpleNamespace(search=SimpleNamespace(formation=None))
    result = rear.reconsider(fake, v, ev, [], guard, dist, dist)
    assert v.actions[result.index(max(result))] == (
        second if delta == (0.02, 0.03) else first
    )
    assert sorted(result) == sorted(dist) and dist[v.actions.index(first)] == 1


def test_samples_and_model_rejection(tmp_path):
    rng = Random(1009)
    tables = [
        Table(i, deal(rng, "train"), i % 2, ("random", "random")) for i in range(12)
    ]
    play(tables, {}, rng)
    x, allowed, targets, y = batch([r.record() for r in tables])
    assert x.shape == (len(y), 10, WIDTH) and len(y) > 0
    assert allowed[range(len(y)), y].all() and targets.any(axis=1).all()
    state = Formation().state_dict()
    with pytest.raises(TypeError):
        restore(None)
    with pytest.raises(ValueError, match="keys"):
        restore(dict(state, fake=torch.ones(1)))
    state["token.0.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="parameter"):
        restore(state)
    if (ROOT / "junqi/web/tactic016.pt").exists():
        with pytest.raises(ValueError, match="051"):
            build(
                ROOT / "junqi/web/tactic016.pt",
                tmp_path / "test.pt",
                formation=tmp_path / "unused",
            )
    payload = torch.load(
        ROOT / "junqi/web/tactic010.pt", weights_only=True, map_location="cpu"
    )
    with pytest.raises(ValueError, match="051"):
        Search(dict(payload, formation052=state))


def test_archived_masked_full_search_choices():
    paths = [ROOT / "experiments" / f"{s}.pt" for s in ("051", "052", "052S")]
    if not all(p.exists() for p in paths):
        pytest.skip("optional 051, 052 and 052S weights")
    torch.set_num_threads(1)
    models = list(map(load_actor, paths))
    for case in CASES:
        v = observe(case["view"])
        assert [list(best(v, invariant(a, v, Random(6817)))) for a in models] == case[
            "moves"
        ]
