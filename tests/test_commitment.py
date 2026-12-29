import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.models.arsenal import Arsenal
from junqi.models.commitment import SIZE, Commitment, alternative, features, forecast
from junqi.models.engagement import Engagement
from junqi.models.opportunity import RankNet
from junqi.models.policy import load_actor
from junqi.models.pursuit import network, routes
from junqi.search.commitment import decision, proposal, reconsider
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.tree import Search, Simulation
from scripts.commitment_data import event
from scripts.fit_commitment import difference, loss
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent / "experiments"


def test_events_use_only_the_first_reply_and_its_actual_target():
    attack = (0, 5, 6, 0)
    assert event([(0, 5, 6, 2)]) == 0
    assert event([(0, 5, 6, 3)]) == 1
    assert event([attack, (1, 8, 6, 3)]) == 2
    assert event([attack, (1, 8, 6, 1)]) == 2
    assert event([attack, (1, 8, 6, 2)]) == 3
    assert event([attack, (1, 2, 7, 1), (0, 6, 1, 4)]) == 3
    assert event([attack]) == 3


def test_two_armies_change_the_result_but_not_the_features():
    row = json.loads((HERE / "arsenal_entrances.json").read_text())
    v = observe(row["view"])
    a = row["referee"] + row["view"]["own"]
    b = a.copy()
    b[0], b[6] = b[6], b[0]
    search = SimpleNamespace(
        engagement=Engagement().eval(),
        opportunity=RankNet().eval(),
        arsenal=Arsenal().eval(),
        pursuit=network().eval(),
        distribution=lambda ev, history: torch.full((25, 12), 1 / 12),
    )
    actor = SimpleNamespace(search=search)
    attack = (5, 0)
    wait = next(m for m in v.actions if m not in routes(v))
    rows = []
    results = []
    for board in (a, b):
        sim = Simulation(board, v.history)
        view = sim.decision()
        assert view == v
        rows.append(
            features(actor, view, attack, wait, [1 / len(v.actions)] * len(v.actions))
        )
        sim.move(attack)
        results.append(event(sim.prefix))
    assert results == [3, 0]
    assert rows[0] == rows[1] and len(rows[0]) == SIZE


@pytest.mark.parametrize("direct", [True, False])
def test_paired_loss_keeps_outcome_labels_out_of_inference(direct):
    model = Commitment(direct=direct)
    x = torch.rand(6, SIZE)
    pred = model(x)
    scores = forecast(*pred)
    assert scores.shape == (6, 5)
    assert torch.allclose(scores.sum(-1), torch.ones(6))
    y = torch.tensor([0, 1, 2, 3, 4, 2])
    obj = loss(pred, torch.tensor([0, 1, 2, 3, 1, 0]), y)
    obj.backward()
    assert all(t.grad.isfinite().all() for t in model.parameters())
    assert torch.equal(forecast(*model(x)), scores)
    assert torch.equal(difference(torch.eye(5)), torch.arange(-1, 1.1, 0.5))


def test_inference_integrates_over_all_counterattack_branches():
    # First outcome implies losing one point by waiting, second gains one.
    p = torch.tensor([[0.25, 0.75, 0, 0]])
    values = torch.eye(5)[[0, 4, 2, 2]][None]
    distribution = forecast(p.log(), values.log())
    assert torch.allclose(distribution, torch.tensor([[0.25, 0.0, 0.0, 0.0, 0.75]]))
    assert difference(distribution).item() == pytest.approx(0.5)


def test_gain_must_clear_threshold_and_cannot_veto_high_probability():
    direct = Commitment(direct=True)
    with torch.no_grad():
        for t in direct.parameters():
            t.zero_()
        x = [0.0] * SIZE
        assert not decision(direct, x)["use"]
        direct.delta.bias[4] = 5
        assert decision(direct, x)["use"]
        x[0] = 0.80
        assert not decision(direct, x)["use"]


def test_only_safe_non_entries_are_considered():
    r = json.loads((HERE / "arsenal_case.json").read_text())
    v = observe(r["view"])
    m = (5, 6)
    prior = [float(a == (52, 46)) for a in v.actions]
    wait = alternative(v, m, prior)
    # The hindsight winner does not preserve the original three-turn hold.
    defence = Defence(v)
    assert defence.check([m, (52, 46)], 3, True) == {m}
    assert wait is not None and wait != (52, 46)
    assert wait not in routes(v) and wait in choices(v)
    assert defence.check([wait], 3, True) == {wait}
    assert proposal(None, v, wait) is None
    assert reconsider(None, v, prior, prior) is prior


def test_invalid_checkpoints_do_not_enable_a_partial_model():
    base = load(HERE.parent / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="commitment"):
        Search(dict(base, commitment062=Commitment().state_dict()))
    with pytest.raises(ValueError, match="commitment"):
        Search(dict(base, direct062=True))


def test_masked_checkpoints_when_installed():
    paths = [EXPERIMENTS / (name + ".pt") for name in ["061", "062", "062D"]]
    if not all(path.exists() for path in paths):
        pytest.skip("requires experimental weights")
    actors = list(map(load_actor, paths))
    cases = json.loads((HERE / "pursuit_cases.json").read_text())
    cases["twins"] = json.loads((HERE / "arsenal_entrances.json").read_text())["view"]
    cases["commitment_race"] = json.loads((HERE / "commitment_race.json").read_text())
    rng = Random(62001)
    for label, case in cases.items():
        v = observe(case)
        baseline, *new = [best(v, invariant(a, v, rng)) for a in actors]
        for i, m in enumerate(new, 1):
            assert m in choices(v)
            if m != baseline:
                plan = proposal(actors[i], v, baseline)
                assert (
                    m == plan["moves"][1]
                    and decision(actors[i].search.commitment, plan["x"])["use"]
                )
        if label == "commitment_race":
            # Declining the entry allows the opposite side to reach our flag.
            assert baseline == (9, 8) and new == [baseline, baseline]
            assert proposal(actors[0], v, baseline)["moves"][1] == (9, 13)
        if label in ("open", "race", "recapture", "twins"):
            assert new == [baseline, baseline]


@pytest.mark.parametrize("direct", [False, True])
def test_calibration_only_adjusts_intercepts(direct):
    from scripts.calibrate_commitment import fit

    net = Commitment(direct=direct)
    x = torch.rand(7, SIZE) * 0.75
    outcome = torch.tensor([0, 2, 3, 0, 2, 2, 1])
    gain = torch.tensor([1.0, -0.5, 0.0, 0.5, 0.0, 1.0, 0.0])
    before = {k: t.clone() for k, t in net.state_dict().items()}
    fit(net, x, outcome, gain)
    for k, t in net.state_dict().items():
        if k not in ("event.bias", "delta.bias"):
            assert torch.equal(t, before[k])
    assert difference(forecast(*net(x))).mean().item() == pytest.approx(
        gain.mean().item(), abs=1e-6
    )
    x[3, 0] = 0.8
    with pytest.raises(ValueError, match="eligible"):
        fit(net, x, outcome, gain)


def test_selected_examples_reject_repeated_rotated_positions(tmp_path):
    from scripts.commitment_selected import jobs

    b = list(range(60))
    rows = [{"initial": b}, {"initial": [-z for z in b[::-1]]}]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="duplicate"):
        list(jobs([tmp_path], False))


def test_reference_cache_is_never_reused_after_first_deviation(monkeypatch):
    from scripts import commitment_pairs as pairs

    calls = []
    models = {k: k for k in ("base", "candidate", "direct")}
    original = (5, 6)
    wait = (52, 46)

    def mock_play(game, board, first, roles, choose):
        # After the fork the reference has no further moves to reuse.
        assert choose("new", State(history=[])) == wait
        assert choose("old", State(history=[0])) == original
        assert choose("new", State(history=[0, 1])) == wait
        return game

    def predict(model, v):
        calls.append((model, len(v.history)))
        return original if model == "base" else wait

    class State:
        def __init__(self, history):
            self.history = history

    monkeypatch.setattr(pairs, "play", mock_play)
    monkeypatch.setattr(pairs, "routes", lambda v: [original])
    monkeypatch.setattr(pairs, "best", lambda v, m: m)
    monkeypatch.setattr(pairs, "probabilities", predict)
    ref = {((), i): {"events": [[0, *original]]} for i in (0, 1)}
    result = pairs.swaps((0, []), models, ref)
    assert result == {"main": [1, 2, 3, 4], "direct": [1, 2, 3, 4]}
    assert calls.count(("base", 1)) == 8
    assert calls.count(("candidate", 2)) == calls.count(("direct", 2)) == 4
