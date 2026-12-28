"""044 must compare the same two actions across public-equivalent worlds."""

from pathlib import Path
from random import Random

import pytest
from test_probe import CASES, paired, view
from test_reply import reply_case

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search import advantage
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.training.storage import append
from scripts.build_verified import build
from scripts.check_draws import choose
from scripts.fit_advantage import fit
from scripts.probe_replay import holdout
from scripts.safe_replay import invariant

WEB = Path(__file__).parents[1] / "junqi/web"
FILE = WEB / "advantage044.json"


def vector(x):
    return [float(x)] + [0.0] * (advantage.WIDTH - 1)


def test_signed_gain_and_invalid_weights():
    coef, margin = advantage.model(vector(0.25), 0.025)
    assert advantage.score(coef, vector(0.5)) == -advantage.score(coef, vector(-0.5))
    for w in (coef[:-1], vector(float("nan")), vector(5)):
        with pytest.raises(ValueError, match="weights"):
            advantage.model(w, margin)
    for x in (-0.01, 1, float("nan")):
        with pytest.raises(ValueError, match="margin"):
            advantage.model(coef, x)


def test_fit_has_no_overlap_or_tuning_on_diagnostic_scores(tmp_path):
    training, validation, reversed_result = [
        tmp_path / name for name in ("a", "b", "c")
    ]

    def row(i, reward=1):
        return {
            "x": vector(1),
            "check": vector(1),
            "scores": [1 - reward, reward],
            "board": str(i),
        }

    append(training, [row(i) for i in range(20)])
    append(validation, [row(i) for i in range(20, 28)])
    append(reversed_result, [row(i, int(i < 24)) for i in range(20, 28)])
    one, two = [fit([training], p) for p in (validation, reversed_result)]
    assert one["weights"] == two["weights"]
    assert one["margin"] == two["margin"]
    assert one["test"]["total"] == 4 and two["test"]["total"] == -4
    with pytest.raises(ValueError, match="overlapping"):
        fit([training], training)
    with pytest.raises(ValueError, match="distinct"):
        fit([training, training], validation)


def test_separate_draws_each_need_gain_and_no_added_raid(monkeypatch):
    v = reply_case("exit")
    old, alt = (15, 5), (15, 11)
    dist = [0.55 * int(a == old) + 0.45 * int(a == alt) for a in v.actions]
    guard = Guard(v, Evidence(v.history))
    assert advantage.shortlist(v, guard, dist) == (old, alt)
    assert advantage.shortlist(v, guard, [float(a == old) for a in v.actions]) is None
    seen = []

    def run(first, second):
        seen.clear()

        def fixed(*args):
            seen.append(args[-1])
            return first if len(seen) == 1 else second

        monkeypatch.setattr(advantage, "features", fixed)
        return advantage.reconsider(
            None, v, None, None, guard, dist, (vector(1), 0.025)
        )

    bad = vector(1)
    bad[advantage.RAID] = 1 / 8
    for x in (bad, None, vector(0.025), vector(-1)):
        assert run(x, vector(1)) == dist
        assert seen == [advantage.PROPOSAL]
        assert run(vector(1), x) == dist
        assert seen == [advantage.PROPOSAL, advantage.CHECK]
    out = run(vector(1), vector(1))
    assert out[v.actions.index(alt)] == dist[v.actions.index(old)]
    assert sorted(out) == sorted(dist)
    guard.danger = {55}
    assert advantage.shortlist(v, guard, dist) is None


@pytest.fixture
def policies(tmp_path):
    if not (WEB / "tactic016.pt").exists():
        pytest.skip("optional 016 weights")

    def make(**opts):
        path = tmp_path / "actor.pt"
        build(
            WEB / "tactic016.pt",
            path,
            committed=True,
            counter=1,
            material=WEB / "exchange037.json",
            **opts,
        )
        return load_actor(path)

    with pytest.raises(ValueError, match="advantage"):
        make(advantage=FILE)
    with pytest.raises(ValueError, match="advantage"):
        make(extend=True, advantage=FILE, mobility=WEB / "mobility043.json")
    return make(extend=True), make(extend=True, advantage=FILE)


def test_known_defences_are_preserved(policies):
    base, actor = policies
    for v, move in [
        (reply_case("guard"), (33, 30)),
        (view(CASES["escape"], 1), (51, 53)),
    ]:
        assert choose(base, v) == choose(actor, v) == move
        assert invariant(actor, v, Random(44)) == probabilities(actor, v)


def test_features_are_antisymmetric_and_blind_to_the_referee(policies):
    base, actor = policies
    v = reply_case("exit")
    ev = Evidence(v.history)
    pred = base.search.distribution(ev, v.history).tolist()
    actions = ((15, 5), (15, 11))
    dist = probabilities(base, v)
    x = advantage.features(base, v, ev, pred, dist, actions)
    assert len(x) == advantage.WIDTH
    reverse = advantage.features(base, v, ev, pred, dist, actions[::-1])
    assert reverse == pytest.approx([-a for a in x], abs=1e-6)
    for board in paired(v, 5, holdout):
        other = Simulation(board, v.history).decision()
        assert other == v
        assert advantage.features(base, other, ev, pred, dist, actions) == x
        assert probabilities(actor, other) == probabilities(actor, v)


def test_confirmed_switch_and_veto_match_public_history_on_both_sides(policies):
    import json

    base, actor = policies
    cases = json.loads(Path(__file__).with_name("advantage_cases.json").read_text())
    for name, case in cases.items():
        v = view(case, 0)
        assert v == view(case, 1)
        ev = Evidence(v.history)
        dist = probabilities(base, v)
        old, trial, expected = (tuple(case[k]) for k in ("old", "trial", "move"))
        assert advantage.shortlist(v, Guard(v, ev), dist) == (old, trial)
        assert choose(base, v) == old
        result = invariant(actor, v, Random(5414))
        assert v.actions[result.index(max(result))] == expected
        assert sorted(result) == sorted(dist)
        if name == "veto":
            pred = base.search.distribution(ev, v.history).tolist()
            w, margin = actor.search.advantage
            proposal, second = [
                advantage.features(base, v, ev, pred, dist, (old, trial), tag)
                for tag in (advantage.PROPOSAL, advantage.CHECK)
            ]
            assert (
                proposal[advantage.RAID] <= 0 and advantage.score(w, proposal) > margin
            )
            assert second[advantage.RAID] > 0 or advantage.score(w, second) <= margin


def test_infeasible_rank_sample_keeps_original_policy(monkeypatch):
    def failed(*args, **kw):
        raise ArithmeticError("quota")

    monkeypatch.setattr(advantage, "assignments", failed)
    v = reply_case("exit")
    guard = Guard(v, Evidence(v.history))
    dist = [0.55 * int(a == (15, 5)) + 0.45 * int(a == (15, 11)) for a in v.actions]
    assert (
        advantage.reconsider(None, v, None, None, guard, dist, (vector(1), 0.025))
        == dist
    )


def test_capture_guard_only_preserves_a_proved_bomb_trade(policies, tmp_path):
    import json

    defender, unguarded = policies
    options = {
        "committed": True,
        "material": WEB / "exchange037.json",
        "counter": 1,
        "extend": True,
        "keep_capture": True,
    }
    path = tmp_path / "protected.pt"
    with pytest.raises(ValueError, match="requires advantage"):
        build(WEB / "tactic016.pt", path, **options)
    build(WEB / "tactic016.pt", path, advantage=FILE, **options)
    protected = load_actor(path)
    assert protected.search.advantage == unguarded.search.advantage
    cases = json.loads(Path(__file__).with_name("advantage_cases.json").read_text())
    for name, case in cases.items():
        v = view(case, 1)
        dist = invariant(protected, v, Random(5474))
        if name != "commander":
            assert dist == probabilities(unguarded, v)
            continue
        guard = Guard(v, Evidence(v.history))
        move = (40, 35)
        assert guard.known[35] == {9}
        assert advantage.captures_commander(v, guard, move)
        assert not advantage.captures_commander(v, guard, (50, 46))
        guard.known = {**guard.known, 35: {8, 9}}
        assert not advantage.captures_commander(v, guard, move)
        assert choose(unguarded, v) == (50, 46)
        assert dist == probabilities(defender, v)
        assert v.actions[dist.index(max(dist))] == move
