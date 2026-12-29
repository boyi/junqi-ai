"""Search decisions are made before the referee attaches either continuation."""

import json
from copy import deepcopy
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.agents.baselines import rule
from junqi.envs.game import deal
from junqi.models.contest import WIDTH, Contest
from junqi.models.policy import load_actor
from junqi.search.joint import MINES
from junqi.search.tree import Simulation
from scripts import search_arena, search_targets
from scripts.fit_search import compare, refit, tensors
from scripts.formation_twins import swap_mine
from scripts.safe_replay import alternate
from scripts.sampling_replay import observe
from scripts.search_labels import context, replay_line

EXAMPLES = json.loads(Path(__file__).with_name("contest_cases.json").read_text())


@pytest.mark.parametrize("case", EXAMPLES)
def test_proposals_ignore_hidden_mine_and_forbid_ties(monkeypatch, case):
    data = EXAMPLES[case]
    v = observe(data["view"])
    m, a = tuple(data["officer"]), tuple(data["engineer"])
    b, _ = next(alternate(v, Random(5169)))
    twin = swap_mine(b, v, m[1])
    assert (b[m[1]] == -11) != (twin[m[1]] == -11)
    other = Simulation(twin, v.history).decision()
    q = torch.full((len(MINES),), 1 / len(MINES), dtype=torch.float64)
    monkeypatch.setattr(search_targets, "forecast", lambda *_: q)
    model = SimpleNamespace(search=SimpleNamespace(formation=None, habit=None))

    def scores(_, v):
        return [float(x == m) for x in v.actions]

    monkeypatch.setattr(search_targets, "probabilities", scores)
    proposal = search_targets.proposal(model, v)
    assert proposal["moves"] == [m, a]
    assert search_targets.proposal(model, other) == proposal
    monkeypatch.setattr(
        search_targets, "probabilities", lambda _, v: [1] * len(v.actions)
    )
    assert search_targets.proposal(model, v) is None
    monkeypatch.setattr(
        search_targets, "probabilities", lambda _, v: [float(x == a) for x in v.actions]
    )
    assert search_targets.proposal(model, v) is None


@pytest.mark.parametrize("side", [0, 1])
def test_referee_checks_both_orientations_split_and_entire_suffix(side):
    board = deal(Random(512), "train")
    r = {"initial": board, "ply": 0, "events": [], "side": side, "first": side}
    v, b = context(r, "train")
    assert b == (board if side == 0 else [-x for x in reversed(board)])
    with pytest.raises(ValueError, match="wrong split"):
        context(r, "valid")
    with pytest.raises(ValueError, match="prefix"):
        context({**r, "side": 1 - side}, "train")
    with pytest.raises(ValueError, match="prefix"):
        context({**r, "events": [[side, 0, 1, 0, -1, -1]]}, "train")
    s = Simulation(b, v.history)
    move = v.actions[rule(v)]
    while not s.game.is_terminal():
        obs = s.decision()
        s.move(obs.actions[rule(obs)])
    line = {
        "events": [list(e) for e in s.prefix],
        "score": (1 + s.game.get_rewards()[0]) / 2,
    }
    replay_line(b, v, move, line)
    with pytest.raises(ValueError, match="incorrect score"):
        replay_line(b, v, move, {**line, "score": -1})
    with pytest.raises(ValueError, match="first move"):
        replay_line(b, v, (0, 0), line)
    with pytest.raises(ValueError, match="incorrect score"):
        replay_line(b, v, move, {**line, "events": line["events"][:-1]})
    line["events"][-1][-1] += 1
    with pytest.raises(ValueError, match="continuation"):
        replay_line(b, v, move, line)


def test_refit_preserves_encoder_and_separates_return_channels():
    base = Contest()
    frozen = deepcopy(base.state_dict())
    rows = [
        {
            "x": [0.5] * WIDTH,
            "p": 0.5,
            "mine": m,
            "fast": [1.0, 0.0],
            "scores": [1.0 - float(m), float(m)],
        }
        for m in (True, False) * 4
    ]
    x, p, mine, fast, slow = tensors(rows)
    assert p.shape == mine.shape
    a = refit(base, x, mine, fast)
    b = refit(base, x, mine, slow)
    assert torch.equal(a.net[0].weight, b.net[0].weight)
    assert search_arena.identical(frozen, base.state_dict())
    assert not search_arena.identical(frozen, a.state_dict())
    assert torch.allclose(a(x), -torch.ones(8, 2).tanh())
    assert torch.allclose(b(x), torch.tensor([[-1.0, 1.0]]).tanh())
    with pytest.raises(ValueError, match="both kinds"):
        refit(base, x, mine & False, fast)


def test_score_must_use_paired_differences_not_separate_win_rates():
    s = torch.tensor([0.1, 0.0, -0.1, 0.3])
    f = torch.tensor([0.2, 0.1, -0.2, 0.0])
    result = compare(s, f, torch.tensor([1.0, -1.0, 1.0, 0.5]))
    assert result["different"] == 2
    assert result["gain"] == 1.5
    assert result["mean"] == 0.375


def test_arena_caches_only_the_masked_control(monkeypatch):
    model = SimpleNamespace(search=SimpleNamespace(contest=None))
    monkeypatch.setattr(
        search_arena,
        "models",
        dict.fromkeys(("control", "fast", "search"), model),
        raising=False,
    )
    observed = []

    def scores(actor, v):
        observed.append(v)
        return [float(i == rule(v)) for i in range(len(v.actions))]

    monkeypatch.setattr(search_arena, "probabilities", scores)
    rows = search_arena.group((8, deal(Random(7821), "test")))
    assert rows["fast"] == rows["search"] == rows["direct"]
    for i, r in enumerate(rows["search"]):
        assert (r["game"], r["first"]) == (9 + i, i % 2)
        assert r["players"][i // 2] == "new"
        assert r["events"] == rows["search"][i % 2]["events"]
    assert len(set(observed)) == len(observed)
    assert len(observed) <= sum(len(r["events"]) for r in rows["search"][:2])


def test_optional_control_actually_prefers_both_recorded_officers():
    path = Path(__file__).parents[1] / "experiments/054H.pt"
    if not path.is_file():
        pytest.skip("optional 054H control")
    model = load_actor(path)
    for data in EXAMPLES.values():
        result = search_targets.proposal(model, observe(data["view"]))
        assert result["moves"] == [tuple(data[k]) for k in ("officer", "engineer")]


def test_direct_audit_preserves_order_when_fast_head_sends_engineer(monkeypatch):
    from scripts import search_audit

    data = EXAMPLES["commander"]
    v = observe(data["view"])
    officer, engineer = tuple(data["officer"]), tuple(data["engineer"])
    actors = {k: SimpleNamespace(search=k) for k in ("control", "fast", "search")}

    def distribution(model, obs, rng):
        action = engineer if model.search == "fast" else officer
        return [float(x == action) for x in obs.actions]

    def estimate(key, obs, first):
        assert first == officer and obs == v
        return SimpleNamespace(move=engineer, gain=0.01 if key == "fast" else -0.02)

    monkeypatch.setattr(search_audit, "invariant", distribution)
    monkeypatch.setattr(search_audit, "assess", estimate)
    pair, _, _ = search_audit.confirm(v, actors, "direct", [engineer, officer])
    assert pair == (officer, engineer)
    with pytest.raises(ValueError, match="do not reproduce"):
        search_audit.confirm(v, actors, "direct", [officer, engineer])
    monkeypatch.setattr(search_audit, "assess", lambda *_: None)
    with pytest.raises(ValueError, match="unrelated"):
        search_audit.confirm(v, actors, "direct", [engineer, officer])


def test_replacement_does_not_allow_changes_to_shared_checkpoint():
    params = {"kind": "x", "weights": [torch.tensor([0.5, 0.25])], "stable": True}
    assert search_arena.identical(params, deepcopy(params))
    assert not search_arena.identical(params, {**params, "stable": 1})
    assert not search_arena.identical(params, {**params, "kind": "y"})
    assert not search_arena.identical(
        params, {**params, "weights": [params["weights"][0].double()]}
    )
    assert not search_arena.identical(
        params, {**params, "weights": [params["weights"][0] + 0.001]}
    )


def test_equal_engineer_frequency_uses_only_predictions_and_keeps_label_totals():
    from scripts.fit_search import evaluate, matched_counts

    a = torch.tensor([0.0, -1.0, 0.5, 1.0])
    b = torch.tensor([1.0, -1.0, 1.0, 1.0])
    y = torch.tensor([1.0, 0.0, -1.0, 0.5])
    scores = matched_counts({"search": a, "fast": b}, y)
    assert scores["2"]["gain"] == {"search": -0.5, "fast": 0.0}
    assert scores["3"]["random_expectation"] == 0.375
    x = torch.zeros(4, WIDTH)
    mask = torch.tensor([False, True, False, True])
    net = Contest()
    rep = evaluate({"fast": net, "search": net}, (x, a * 0, mask, -y, y))
    assert rep["all"]["fast_always"] == -0.5
    assert rep["all"]["always"] == 0.5
    assert "chosen" in rep["all"]["fast"]
