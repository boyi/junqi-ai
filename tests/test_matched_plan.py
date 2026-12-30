import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.matched_value import ALL, SEEDS, WIDTHS, scores, summarize, validate
from junqi.models.policy import load_actor
from junqi.search.clearance_plan import Plan
from junqi.search.matched import DRAWS, armies, fast, gain, starts, systematic
from junqi.search.matched_plan import Comparison
from junqi.search.tree import Simulation
from junqi.web.service import Service
from scripts.challenge_routes import totals as human_totals
from scripts.challenge_routes import trials
from scripts.fit_matched import corrected, panel
from scripts.matched_rows import LABEL_SEEDS, PUBLIC_SEEDS
from scripts.matched_trial import fork, totals
from scripts.mine_flip import worlds
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def view(key):
    x = json.loads(Path(__file__).with_name("intent_cases.json").read_text())[str(key)]
    assert set(x) == {"own", "events", "first"}
    return reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])


def test_strata_skip_zero_mass_and_preserve_half_weights():
    a = list(systematic([0, 3, 0, 3, 0], 16, Random(86)))
    assert a == list(systematic([0, 3, 0, 3, 0], 16, Random(86)))
    assert sorted(a) == [1] * 8 + [3] * 8
    assert list(systematic([0, 1], 1, Random(86))) == [1]
    for weights in ([0, 0], [], [-1, 2], [1, float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            list(systematic(weights, 1, Random(86)))


def test_paired_spread_distinguishes_reversals_from_steady_ties():
    a = [(0, 1), (1, 0)] * 8
    b = [(1, 1), (0, 0)] * 8
    assert gain(a) == gain(b) == 0
    assert summarize(a) == (0.5, 0.5, 0.5, 0.5, 1.0)
    assert summarize(b) == (0.5, 0.5, 0, 0, 0)
    with pytest.raises(ValueError):
        summarize(a[:-1])
    with pytest.raises(ValueError):
        gain([(1, 0.2)])


def test_corrected_gain_clips_unhelpful_or_excessive_correction():
    y = torch.tensor([-1.0, 0.0, 1.0])
    assert corrected(y, y)[1] == 1.0
    assert corrected(y, 2 * y)[1] == 0.5
    assert corrected(y, -y)[1] == 0.0
    assert corrected(y, torch.zeros_like(y))[1] == 0.0
    assert torch.equal(corrected(y, 2 * y)[0], torch.zeros_like(y))


def test_public_panels_reject_target_streams_and_missing_worlds():
    assert PUBLIC_SEEDS == SEEDS and not set(SEEDS) & set(LABEL_SEEDS)
    groups = [
        {"seed": s, "boards": [None] * DRAWS, "pairs": [(1, 0)] * DRAWS} for s in SEEDS
    ]
    assert len(panel(groups, SEEDS)) == 16
    with pytest.raises(ValueError):
        panel(groups, LABEL_SEEDS[:2])
    groups[1]["pairs"].pop()
    with pytest.raises(ValueError):
        panel(groups, SEEDS)


def test_matched_weights_are_strict_and_score_every_fold():
    model = {
        tag: [[1.0] + [0.0] * (width - 1) for _ in range(5)]
        for tag, width in WIDTHS.items()
    }
    assert scores(validate(model), [1] * len(ALL))["086"] == (1.0,) * 5
    with pytest.raises(ValueError):
        scores(validate(model), [float("nan")] * len(ALL))
    model["086R"][3][2] = float("inf")
    with pytest.raises(ValueError):
        validate(model)
    with pytest.raises(ValueError):
        validate({})


def test_matched_decision_and_ablations_are_separate():
    m = (35, 30)
    proposal = Plan(8, m, m, None, 0.1, m)
    d = Comparison(
        proposal,
        None,
        None,
        0.3,
        None,
        (((1, 0),),),
        {"086": (0.1,) * 5, "086R": (0.1, 0, 0.1, 0.1, 0.1), "086B": (-0.1,) * 5},
    )
    assert d.action() == d.action("085") == d.action("084") == m
    assert not d.action("086B") and not d.action("086R") and not d.action("086M")
    assert replace(d, warning="last_engineer").action() is None
    reroute = replace(d, proposal=replace(proposal, original=(36, 31)))
    assert reroute.action("086B") == m
    assert replace(reroute, warning="flag_race").action("086B") is None
    assert replace(d, proposal=replace(proposal, selected=None)).action() is None


def test_duels_do_not_reverse_the_focal_score_twice():
    early = (12, 1, (46, 45), 8)
    late = (21, 0, (35, 30), 6)
    first = {("084", 1): early, ("086", 0): late}
    assert fork(first, "duel", 0) == early
    assert fork(first, "matched", 0) == late
    assert fork(first, "prev", 0) == late
    row = {"key": [2], "pair": [{"result": [0]}, {"result": [2]}]}
    x = {
        "first": 0,
        "side": 0,
        "mover": 1,
        "mode": "duel",
        "score": 0.0,
        "base": 1.0,
        "line": {"score": 1.0},
    }
    assert totals(row, {"key": [2], "games": [x]})["duel"] == [0.0, 0.5, 0.0, 0.5]
    for change in ({"mode": "matched"}, {"score": 1.0}, {"side": 9}):
        with pytest.raises(ValueError):
            totals(row, {"key": [2], "games": [{**x, **change}]})


def models():
    if not (ROOT / "086.pt").exists():
        pytest.skip("requires frozen matched weights")
    torch.set_num_threads(1)
    return load_actor(ROOT / "086.pt"), load_actor(ROOT / "061.pt")


@pytest.mark.parametrize(
    ("key", "warning"),
    [(74, "flag_race"), (293, "last_engineer"), (186, None), (91, None)],
)
def test_masked_pairs_and_full_policy_are_identical_across_compatible_armies(
    key, warning
):
    a, b = models()
    v = view(key)
    old = best(v, probabilities(b, v))
    d = a.search.plan(a, v, old, neural_prior(a, v))
    assert d.warning == warning
    assert bool(d.panels) == (warning is None)
    dist = probabilities(a, v)
    assert best(v, dist) == (d.action() or old)
    sampled = armies(a.search, v, seed=SEEDS[0])
    assert len(sampled) == DRAWS
    j = d.proposal.target
    for _, u in worlds(v, j, 86621):
        assert u == v
        assert armies(a.search, u, seed=SEEDS[0]) == sampled
        assert a.search.plan(a, u, old, neural_prior(a, u)) == d
        assert probabilities(a, u) == dist


def test_matched_neural_rollouts_use_both_private_views():
    a, base = models()
    v = view(91)
    old = best(v, probabilities(base, v))
    m = a.search.plan(a, v, old, neural_prior(a, v)).proposal.selected
    boards = armies(a.search, v, seed=SEEDS[0])
    sims = list(starts(v, old, m, boards))
    for i, board in enumerate(boards):
        assert Simulation(board, v.history).decision() == v
        for sim in sims[2 * i : 2 * i + 2]:
            assert sim.game.current_player() == 1
            assert all(z >= 0 or z in (-13, -12) for z in sim.decision().board)
    assert fast(a, v, old, m, boards) == fast(base, v, old, m, boards)
    with pytest.raises(ValueError):
        list(starts(v, m, m, boards))


def test_replay_folder_cannot_install_086(tmp_path):
    f = tmp_path / "TACTIC-086"
    f.mkdir()
    (f / "actor.pt").touch()
    (f / "replay.jsonl").write_text('{"events":[]}\n')
    assert "TACTIC-086" not in Service(tmp_path).catalog()["models"]


def test_local_opt_in_is_per_match(tmp_path, monkeypatch):
    models()
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    assert "TACTIC-086" not in trials(ROOT, include_085=True)
    current = trials(ROOT, include_086=True)
    service = Service(trials=current)
    assert service.catalog()["models"][-1] == "TACTIC-086"
    for opted in (False, True, False):
        token = service.handle(
            {"op": "new", "model": "TACTIC-086", "first": 0, "side": 1}
        )["token"]
        state = service.handle(
            {"op": "begin", "token": token, "volunteer": opted, "participant": "0" * 32}
        )
        assert "opening" not in state and "initial" not in state
        assert all(z >= 0 or z in (-13, -12) for z in state["cells"])
    row = list(human_totals(current))[-1]
    assert (row["started"], row["completed"]) == (1, 0)
    assert not service.catalog()["logs"]
