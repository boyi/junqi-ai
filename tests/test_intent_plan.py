import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.intent_value import SEEDS, WIDTH, Continuation, estimate, restore
from junqi.models.policy import load_actor
from junqi.search.clearance_plan import Plan
from junqi.search.intent import LIMIT, NAMES, outcomes, public_child
from junqi.search.intent_plan import Decision
from junqi.web.service import Service
from scripts.challenge_routes import totals as human_totals
from scripts.challenge_routes import trials
from scripts.fit_intent import train
from scripts.intent_trial import fork, totals
from scripts.mine_flip import worlds
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def view(key):
    x = json.loads(Path(__file__).with_name("intent_cases.json").read_text())[str(key)]
    assert set(x) == {"own", "events", "first"}
    return reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])


def test_combat_groups_by_observed_result():
    b = [0] * 60
    b[11], b[6] = -13, 2
    weights = [1.0] * 12
    assert outcomes(b, {1, 2, 3, 4, 10, 11}, 11, 6, {11, 6}, weights) == pytest.approx(
        {
            (1, 11, 6, 1, -1, -1): 0.4,
            (1, 11, 6, 2, -1, -1): 0.2,
            (1, 11, 6, 3, -1, -1): 0.4,
        }
    )
    b[6] = 9
    b[56] = 12
    # An enemy commander losing the exchange discloses an unknown flag.
    # The corresponding probability is retained outside the searched tree.
    assert outcomes(b, {1, 9, 10}, 11, 6, {11, 6, 56}, weights) == pytest.approx(
        {(1, 11, 6, 2, -1, -1): 1 / 3, (1, 11, 6, 3, 56, -1): 1 / 3, None: 1 / 3}
    )


def test_rail_turn_requires_engineer_even_with_an_ambiguous_origin():
    b = [0] * 60
    b[5] = -13
    b[17] = 5
    turn = (1, 5, 17, 2, -1, -1)
    assert outcomes(b, {1, 7}, 5, 17, {5, 17}, [1.0] * 12) == {turn: 1.0}
    with pytest.raises(ValueError):
        outcomes(b, {7}, 5, 17, {5, 17}, [1.0] * 12)


def test_marginalization_uses_each_members_own_probabilities():
    torch.set_num_threads(1)
    nets = [Continuation() for _ in SEEDS]
    with torch.no_grad():
        for n, net in enumerate(nets):
            for v in net.parameters():
                v.zero_()
            net.outcome.bias[n % 2] = 4
            net.value.bias[n % 2] = 1
    p, y = estimate(nets, torch.zeros(2, WIDTH))
    assert torch.allclose(p.sum(-1), torch.ones(2))
    assert (y > 0.7).all()
    weights = [a.state_dict() for a in nets]
    restore(weights)
    with pytest.raises(ValueError):
        restore(weights[:-1])
    weights[0]["scale"][0] = 0
    with pytest.raises(ValueError):
        restore(weights)
    weights[0]["scale"][0] = float("nan")
    with pytest.raises(ValueError):
        restore(weights)


def test_deterministic_training_and_distinct_snapshots():
    torch.set_num_threads(1)
    x = torch.arange(9 * WIDTH).reshape(9, -1).float() / 100
    y = torch.tensor([-1.0, 0.0, 1.0] * 3)
    z = torch.arange(9) % 3
    a = train(x, y, z, [1, 3])
    b = train(x, y, z, [3])
    for s, t, u in zip(a[1], a[3], b[3], strict=True):
        assert all(torch.equal(t[k], u[k]) for k in t)
        assert not torch.equal(s["outcome.weight"], t["outcome.weight"])


def test_guard_and_learned_value_can_each_veto():
    m = (11, 6)
    d = Decision(Plan(8, m, m, None, 0.1, m), None, None, 0.3, "flag_race")
    assert d.action("085L") == d.action("084") == m
    assert d.action() is None and d.action("085G") is None
    for gain in (-0.1, 0.0):
        u = replace(d, gain=gain, warning=None)
        assert u.action("085G") == m and u.action() is None and u.action("085L") is None
    with pytest.raises(ValueError):
        d.action("xxx")


def test_duel_inverts_a_first_departure_by_the_other_seat():
    earlier = (6, 1, (46, 45), 8)
    later = (11, 0, (35, 30), 6)
    candidates = {("084", 1): earlier, ("085", 0): later}
    assert fork(candidates, "duel", 0) == earlier
    assert fork(candidates, "joint", 0) == later
    assert fork(candidates, "duel", 1) is None
    row = {"key": [3], "pair": [{"result": [0]}, {"result": [2]}]}
    x = {
        "first": 0,
        "side": 0,
        "mode": "duel",
        "mover": 1,
        "base": 1.0,
        "score": 0.0,
        "line": {"score": 1.0},
    }
    z = {"key": [3], "games": [x]}
    assert totals(row, z)["duel"] == [0.0, 0.5, 0.0, 0.5]
    for bad in ({**x, "score": 1.0}, {**x, "side": 2}, {**x, "base": 0.5}):
        with pytest.raises(ValueError):
            totals(row, {"key": [3], "games": [bad]})


@pytest.mark.parametrize(
    ("key", "warning"),
    [(293, "last_engineer"), (74, "flag_race"), (91, None), (186, None)],
)
def test_085_forecast_invariant_across_two_hidden_targets(key, warning):
    if not (ROOT / "085.pt").exists():
        pytest.skip("requires 085 parameters")
    torch.set_num_threads(1)
    actor = load_actor(ROOT / "085.pt")
    base = load_actor(ROOT / "061.pt")
    v = view(key)
    ref = probabilities(base, v)
    old = best(v, ref)

    def evaluate(u):
        return actor.search.plan(actor, u, old, neural_prior(actor, u))

    d = evaluate(v)
    assert d.warning == warning
    x = dict(zip(NAMES, d.forecast.features, strict=True))
    assert len(d.forecast.branches) <= LIMIT
    assert x["unmodeled"] + x["available"] + x["lose_access"] == pytest.approx(1.0)
    assert x["searched"] == pytest.approx(
        x["follow"] + x["quiet_pivot"] + x["different_attack"]
    )
    assert 0 <= x["searched"] <= x["available"] + 1.0e-8
    assert sum(d.probabilities) == pytest.approx(1.0)
    for e, _, action in d.forecast.branches:
        u = public_child(v, d.proposal.selected, e)
        assert action == best(u, probabilities(base, u))
    dist = probabilities(actor, v)
    if warning:
        assert dist == ref
    for _, u in worlds(v, d.proposal.target, 85103):
        assert u == v and evaluate(u) == d and probabilities(actor, u) == dist


def test_085_cannot_be_installed_from_a_replay_folder(tmp_path):
    folder = tmp_path / "TACTIC-085"
    folder.mkdir()
    (folder / "actor.pt").touch()
    (folder / "replay.jsonl").write_text('{"events":[]}\n')
    assert "TACTIC-085" not in Service(tmp_path).catalog()["models"]


def test_085_remains_explicit_and_voluntary(tmp_path, monkeypatch):
    if not (ROOT / "085.pt").exists():
        pytest.skip("requires 085 parameters")
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    assert "TACTIC-085" not in trials(ROOT, include_084=True)
    current = trials(ROOT, include_085=True)
    svc = Service(trials=current)
    assert svc.catalog()["models"][-2:] == ["TACTIC-084", "TACTIC-085"]
    for opted in (False, True):
        token = svc.handle({"op": "new", "model": "TACTIC-085", "first": 0, "side": 1})[
            "token"
        ]
        out = svc.handle(
            {"op": "begin", "token": token, "volunteer": opted, "participant": "0" * 32}
        )
        assert all(k >= 0 or k in (-12, -13) for k in out["cells"])
        assert len(list(tmp_path.glob("*.json"))) == int(opted)
    counts = list(human_totals(current))
    assert counts[-1]["started"] == 1 and counts[-1]["completed"] == 0
    assert not any(x["started"] for x in counts[:-1])


def test_target_reclassification_requires_the_actual_next_move():
    from scripts.fit_intent import event

    stage = (36, 31)
    v = view(74)
    prefix = [[0, *stage, 0, -1, -1], [1, 23, 29, 0, -1, -1]]
    u = public_child(v, stage, tuple(prefix[1]))
    assert (31, 8) in u.actions and u.board[31] == 1
    assert event(v, stage, 8, prefix + [[0, 31, 8, 1, -1, -1]]) == 2
    other = next(m for m in u.actions if m[1] != 8 and not u.board[m[1]])
    assert event(v, stage, 8, prefix + [[0, *other, 0, -1, -1]]) == 1
    assert event(v, stage, 8, prefix) == 0
    lost = [[0, 14, 34, 0, -1, -1], [1, 38, 33, 1, -1, -1], [0, 34, 19, 0, -1, -1]]
    assert event(view(293), (14, 34), 8, lost) == 0


def test_intervention_uses_the_reconstructed_observation(monkeypatch):
    from scripts import intent_commitment as intervention

    v = public_child(view(74), (36, 31), (1, 23, 29, 0, -1, -1))
    monkeypatch.setattr(intervention, "actor", None, raising=False)
    monkeypatch.setattr(
        intervention,
        "neural_prior",
        lambda _a, u: [1 / len(u.actions)] * len(u.actions),
    )
    m, eligible = intervention.intervened(v, 8)
    assert v.board[m[0]] == 1 and m[1] == 8 and m in v.actions
    assert isinstance(eligible, bool)


def test_abstaining_outside_training_domain_never_bypasses_protection():
    from scripts.intent_reroute import select

    original = (30, 36)
    safe = (30, 35)
    proposal = Plan(6, original, safe, None, 0.1, safe)
    d = Decision(proposal, None, None, -0.04, None)
    assert d.action() is None and select(d) == safe
    assert select(replace(d, warning="flag_race")) is None
    assert select(replace(d, proposal=replace(proposal, selected=None))) is None
    assert select(replace(d, proposal=replace(proposal, original=safe))) is None


def test_development_reroute_across_compatible_307_armies():
    from scripts.afterstate_pairs import load
    from scripts.intent_reroute import RerouteSearch

    if not (ROOT / "085.pt").exists():
        pytest.skip("requires 085 parameters")
    torch.set_num_threads(1)
    x = json.loads(Path(__file__).with_name("clearance_decisions.json").read_text())[
        "307"
    ]
    v = reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])
    actor = load_actor(ROOT / "085.pt")
    assert best(v, probabilities(actor, v)) == (30, 5)
    actor.search = RerouteSearch(load(ROOT / "085.pt"))
    ref = probabilities(actor, v)
    assert best(v, ref) == (30, 35)
    for _, u in worlds(v, 6, 85073):
        assert u == v and probabilities(actor, u) == ref
