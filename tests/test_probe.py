"""One public decision for two worlds with opposite target labels."""

import json
from pathlib import Path
from random import Random

import pytest
from test_rescue import view

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.probe import WIDTH, features, propose, reconsider, value, weights
from junqi.search.tree import Simulation
from scripts.build_verified import build
from scripts.check_draws import choose
from scripts.fit_probe import fit
from scripts.probe_replay import holdout
from scripts.probe_train import training, twins
from scripts.safe_replay import alternate, invariant

WEB = Path(__file__).parents[1] / "junqi/web"
CASES = json.loads(Path(__file__).with_name("probe_cases.json").read_text())
MANIFEST = WEB / "probe041.json"


def paired(v, j, belongs):
    rng = Random(322)
    for _ in range(50):
        for board, w in alternate(v, rng):
            if not belongs(board):
                continue
            assert w == v
            pair = twins(board, v, j, rng, belongs=belongs)
            if pair:
                return pair
    raise AssertionError("no matching pair")


@pytest.mark.parametrize(
    "key,j", [("train", 9), ("clear", 6), ("press", 9), ("direct", 9)]
)
def test_target_swap_preserves_all_observations_and_split(key, j):
    v = view(CASES[key], 0)
    assert view(CASES[key], 1) == v
    belongs = training if key == "train" else holdout
    other, mine = paired(v, j, belongs)
    changed = [i for i in range(60) if other[i] != mine[i]]
    assert len(changed) == 2 and j in changed
    assert 1 <= -other[j] <= 10 and mine[j] == -11
    for b in (other, mine):
        assert belongs(b)
        assert Simulation(b, v.history).decision() == v
    if key != "train":
        with pytest.raises(ValueError, match="eligible"):
            twins(other, v, j, Random(13))


def test_legal_camp_route_and_emergency_override():
    v = view(CASES["clear"], 0)
    g = Guard(v, Evidence(v.history))
    move, alt = (5, 6), (5, 11)
    prior = [float(m == move) for m in v.actions]
    assert propose(v, move, g, prior) == alt
    pred = [[1 / 12] * 12 for _ in range(25)]
    x = features(v, move, alt, pred, prior)
    assert len(x) == WIDTH
    model = weights([[0.2] + [0.0] * (WIDTH - 1)] * 2)
    out = reconsider(model, v, g, pred, prior, prior)
    assert v.actions[out.index(max(out))] == alt
    g.danger = {53}
    assert reconsider(model, v, g, pred, prior, prior) == prior
    g.danger = set()
    g.forced = {move}
    assert propose(v, move, g, prior) is None
    g.forced = set()
    g.known[6] = {11}
    assert propose(v, move, g, prior) is None


def test_paired_advantages_and_rejecting_overlapping_samples(tmp_path):
    model = weights([[-0.1] + [0.0] * (WIDTH - 1), [0.2] + [0.0] * (WIDTH - 1)])
    x = [1.0] + [0.0] * (WIDTH - 1)
    assert value(model, x) == pytest.approx(-0.025)
    assert value(model, x, balanced=True) == pytest.approx(0.05)
    for data in (model[:1], [[0.0]] * 2, [[float("nan")] * WIDTH] * 2):
        with pytest.raises(ValueError):
            weights(data)
    train = tmp_path / "train.jsonl"
    check = tmp_path / "check.jsonl"
    sample = {"score": [1.0, 0.0, 0.0, 0.5], "boards": ["a", "b"], "x": x}
    train.write_text(json.dumps(sample))
    check.write_text(json.dumps(dict(sample, boards=["c", "c"])))
    with pytest.raises(ValueError, match="distinct"):
        fit([train], check)
    check.write_text(json.dumps(dict(sample, boards=["c", "a"])))
    with pytest.raises(ValueError, match="overlapping"):
        fit([train], check)
    check.write_text(json.dumps(dict(sample, boards=["c", "d"])))
    result = fit([train], check)
    assert result["delta"] == [-1.0, 0.5]
    assert result["mse"] == pytest.approx([0.0, 0.0])


def test_policy_against_mine_and_nonmine_and_followup(tmp_path):
    source = WEB / "tactic016.pt"
    if not source.exists():
        pytest.skip("optional 016 weights")
    path = tmp_path / "probe.pt"
    args = {"committed": True, "material": WEB / "exchange037.json", "counter": 1.0}
    build(source, path, **args)
    old = load_actor(path)
    with pytest.raises(ValueError, match="probe"):
        build(source, path, **args, balanced_probe=True)
    with pytest.raises(ValueError, match="probe"):
        build(source, path, **args, probe=MANIFEST, minefield=WEB / "field040.json")
    build(source, path, **args, probe=MANIFEST)
    actor = load_actor(path)
    build(source, path, **args, probe=MANIFEST, balanced_probe=True)
    control = load_actor(path)
    for name, move, trial, balanced in [
        ("clear", (5, 6), (5, 11), (5, 11)),
        ("press", (14, 9), (14, 9), (14, 13)),
        ("direct", (49, 9), (33, 9), (33, 9)),
    ]:
        v = view(CASES[name], 1)
        assert choose(old, v) == move
        assert choose(control, v) == balanced
        dist = invariant(actor, v, Random(221))
        assert v.actions[dist.index(max(dist))] == trial
        for b in paired(v, move[1], holdout):
            assert probabilities(actor, Simulation(b, v.history).decision()) == dist
    follow = view(CASES["follow"], 1)
    assert follow.history[:-2] == view(CASES["clear"], 0).history
    assert follow.board[54] == 1 and choose(actor, follow) == (54, 6)


def test_existing_third_turn_defence_still_works_with_probes(tmp_path):
    from junqi.search.rescue import Defence, defend

    v = view(CASES["escape"], 0)
    assert v == view(CASES["escape"], 1)
    proof = Defence(v)
    assert proof.check(v.actions, 2, True) == {(47, 52), (51, 52), (51, 53)}
    assert proof.check([(47, 52)], 3, False) == {(47, 52)}
    assert proof.check(v.actions, 3, True) == {(51, 53)}
    prior = [float(m == (36, 31)) + 0.1 * float(m == (47, 52)) for m in v.actions]
    result = defend(v, proof.guard, prior, prior, extend=True)
    assert v.actions[result.index(max(result))] == (51, 53)

    source = WEB / "tactic016.pt"
    if source.exists():
        path = tmp_path / "combined.pt"
        args = {
            "committed": True,
            "material": WEB / "exchange037.json",
            "counter": 1.0,
            "probe": MANIFEST,
        }
        for extend, move in [(False, (47, 52)), (True, (51, 53))]:
            build(source, path, **args, extend=extend)
            scores = invariant(load_actor(path), v, Random(475))
            assert v.actions[scores.index(max(scores))] == move
