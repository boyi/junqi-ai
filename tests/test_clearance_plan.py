"""No referee ranks in the 084 inputs. Contrast confirmed danger with uncertain gains."""

import json
from pathlib import Path

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.clearance_value import NAMES, recapture, validate, value
from junqi.models.policy import load_actor
from junqi.search.clearance_plan import ClearanceSearch
from junqi.web.service import Service
from scripts.afterstate_pairs import load
from scripts.challenge_routes import totals as human_totals
from scripts.challenge_routes import trials
from scripts.clearance_trial import earliest, totals
from scripts.fit_clearance import crossfit, folds, samples
from scripts.mine_flip import worlds
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def view(key):
    path = "clearance_decisions" if isinstance(key, int) else key
    raw = json.loads(Path(__file__).with_name(path + ".json").read_text())
    x = raw[str(key)] if isinstance(key, int) else raw
    assert set(x) == {"first", "events", "own"}
    return reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])


@pytest.mark.parametrize(
    ("support", "result"),
    [
        (0, (0.6, 0.0, 0.4)),
        (8, (0.0, 0.2, 0.8)),
        (10, (0.0, 0.0, 1.0)),
    ],
)
def test_survival_trade_and_absence_of_support_are_distinct(support, result):
    # Enemy starts on B3. After it attacks B2, B1 can answer along the railway.
    b = [0] * 60
    b[5:8] = [support, 1, -13]
    assert recapture(b, 6, 7, {1, 5, 8, 9, 10}, [1.0] * 12) == pytest.approx(result)
    with pytest.raises(ValueError):
        recapture(b, 6, 7, {11}, [1.0] * 12)


def test_counter_can_be_likely_without_losing_the_entry():
    b = [0] * 60
    b[5:8] = [8, 1, -13]
    p = [0.0] * 12
    p[1], p[8] = 0.9, 0.1
    a, w, r = recapture(b, 6, 7, {2, 9}, p)
    assert (a, w, r) == pytest.approx((0.0, 0.9, 0.9))
    assert recapture(b, 6, 7, {9}, p) == (0.0, 0.0, 0.0)


def test_sources_never_cross_folds_and_fixed_features_are_stable():
    sources = ["a", "b", "a", "b", "b", "c"]
    x = torch.tensor([[1.0, i % 2, 0.0] for i in range(6)], dtype=torch.float64)
    y = torch.tensor([0.0, 1.0, 0.0, 0.5, 0.0, 1.0], dtype=torch.float64)
    for held in folds(sources):
        assert all(
            held[i] == held[j]
            for i, s in enumerate(sources)
            for j, t in enumerate(sources)
            if s == t
        )
    _, pred, w = crossfit(x, y, sources)
    assert torch.isfinite(pred).all() and w[-1] == 0
    assert torch.equal(pred, crossfit(x, y, sources)[1])
    with pytest.raises(ValueError):
        list(folds(["same"] * 3))


def test_mismatched_or_corrupt_labels_rejected(tmp_path):
    k = {
        "key": ["a", 0, 1, 3],
        "side": 0,
        "move": [11, 10],
        "target": 5,
        "blocked": False,
    }
    x = {**k, "features": [1.0] + [0.0] * (len(NAMES) - 1)}
    y = {**k, "base": 0.5, "line": {"score": 1.0, "events": [[0, 11, 10, 0, -1, -1]]}}
    (tmp_path / "fit-x.jsonl").write_text(json.dumps(x) + "\n")
    path = tmp_path / "fit.jsonl"
    path.write_text(json.dumps(y) + "\n")
    assert samples(tmp_path, "fit")[1].item() == 0.5
    for wrong in [
        {**y, "side": 1},
        {**y, "target": 2},
        {**y, "line": {"score": 1.0, "events": [[0, 11, 10, 1, -1, -1]]}},
    ]:
        path.write_text(json.dumps(wrong) + "\n")
        with pytest.raises(ValueError):
            samples(tmp_path, "fit")
    with pytest.raises(ValueError):
        validate([float("nan")] * len(NAMES))
    with pytest.raises(ValueError):
        value([1.0, 2.0], [3.0])


def test_head_to_head_uses_first_actual_departure_and_movers_perspective():
    ref = (9, 1, (5, 6), 7)
    trial = (14, 0, (8, 7), 9)
    first = {("082Q", 1): ref, ("084", 0): trial}
    assert earliest(first, "duel", 0) == ref
    assert earliest(first, "duel", 1) is None
    assert earliest(first, "value", 0) == trial
    row = {"key": [1], "pair": [{"result": [0]}, {"result": [1]}]}
    game = {
        "mode": "duel",
        "first": 0,
        "side": 0,
        "mover": 1,
        "score": 0.0,
        "base": 1.0,
        "line": {"score": 1.0},
    }
    data = {"key": [1], "games": [game]}
    assert totals(row, data)["duel"] == [0.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        totals(row, {**data, "games": [game, game]})
    game["score"] = 1.0
    with pytest.raises(ValueError):
        totals(row, data)


@pytest.mark.parametrize(
    ("key", "proposal", "safe"),
    [
        ("flag_timing", (59, 54), None),
        ("escort_case", (46, 52), None),
        (346, (7, 13), None),
        (307, (30, 36), (30, 35)),
        (166, (36, 31), (36, 31)),
        (150, (14, 39), (14, 39)),
    ],
)
def test_flag_constraints_and_score_sign_across_hidden_target_swaps(
    key, proposal, safe
):
    path = ROOT / "083.pt"
    if not path.exists():
        pytest.skip("requires frozen 083")
    torch.set_num_threads(1)
    v = view(key)
    base = load_actor(ROOT / "061.pt")
    agent = load_actor(path)
    ref = probabilities(base, v)
    old = best(v, ref)
    prior = neural_prior(agent, v)
    payload = load(path)
    for sign in (1.0, 0.0, -1.0):
        agent.search = ClearanceSearch(
            dict(payload, clearance084=[sign] + [0.0] * (len(NAMES) - 1))
        )
        plan = agent.search.evaluate(v, old, prior)
        assert (plan.original, plan.protected) == (proposal, safe)
        assert plan.selected == (safe if sign > 0 else None)
        if plan.features is not None:
            x = dict(zip(NAMES, plan.features, strict=True))
            assert 0 <= x["retake"] <= x["remove"] + 1e-9 <= x["counter"] + 2e-9
            assert x["mine_probe"] <= x["open"] + 1e-9
        expected = probabilities(agent, v)
        if not plan.selected:
            assert expected == ref
        else:
            assert best(v, expected) == safe
        for _, u in worlds(v, plan.target, 84288):
            assert u == v and probabilities(agent, u) == expected


def test_model_unavailable_from_a_replay_folder(tmp_path):
    folder = tmp_path / "TACTIC-084"
    folder.mkdir()
    (folder / "actor.pt").touch()
    (folder / "replay.jsonl").write_text("{}\n")
    assert "TACTIC-084" not in Service(tmp_path).catalog()["models"]


def test_084_challenge_is_explicit_and_opt_in(tmp_path, monkeypatch):
    if not (ROOT / "084.pt").exists():
        pytest.skip("requires trained 084")
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    assert "TACTIC-084" not in trials(ROOT)
    models = trials(ROOT, include_084=True)
    svc = Service(trials=models)
    assert "TACTIC-084" in svc.catalog()["models"]
    for volunteer in (False, True):
        token = svc.handle({"op": "new", "model": "TACTIC-084", "side": 1, "first": 0})[
            "token"
        ]
        state = svc.handle(
            {
                "op": "begin",
                "token": token,
                "volunteer": volunteer,
                "participant": "0" * 32,
            }
        )
        assert all(x >= 0 or x in (-12, -13) for x in state["cells"])
        assert len(list(tmp_path.glob("*.json"))) == int(volunteer)
    stats = list(human_totals(models))
    assert stats[-1]["started"] == 1 and not stats[-1]["completed"]
    assert all(x["started"] == 0 for x in stats[:-1])
