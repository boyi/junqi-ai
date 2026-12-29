"""Regression prefixes contain only one player's setup and public events."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.models.contest import WIDTH, Contest, features, mix
from junqi.models.formation import restore_into
from junqi.models.policy import load_actor
from junqi.search import contest
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.joint import MINES
from junqi.search.rescue import Defence
from junqi.search.tree import Search, Simulation
from scripts.contest_examples import contests
from scripts.contest_features import encode
from scripts.contest_replay import inspect
from scripts.formation_twins import swap_mine
from scripts.safe_replay import alternate
from scripts.sampling_replay import observe
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1]
CASES = json.loads(Path(__file__).with_name("contest_cases.json").read_text())


def case(name="commander"):
    row = CASES[name]
    return observe(row["view"]), tuple(row["officer"]), tuple(row["engineer"])


@pytest.mark.parametrize("name", CASES)
def test_hidden_mine_exchange_preserves_proposals_and_input(name):
    v, m, a = case(name)
    assert (m, a) in set(contests(v))
    b, view = next(alternate(v, Random(5169)))
    twin = swap_mine(b, v, m[1])
    assert (b[m[1]] == -11) != (twin[m[1]] == -11)
    other = Simulation(twin, v.history).decision()
    assert other == view == v
    g = Guard(v, Evidence(v.history))
    q = torch.full((len(MINES),), 1 / len(MINES), dtype=torch.float64)
    x, p = features(v, g, m, a, q)
    assert 0 < p < 1 and len(x) == WIDTH
    assert (x, p) == features(other, Guard(other, Evidence(other.history)), m, a, q)
    assert set(contests(v)) == set(contests(other))
    assert contest.allowed(v, g, m, a)
    assert not contest.allowed(replace(v, quiet=24), g, m, a)
    with pytest.raises(ValueError, match="shared target"):
        features(v, g, m, (a[0], a[1] - 1), q)
    with pytest.raises(ValueError, match="illegal"):
        encode(v, (m, (m[0], m[0])), None)


def test_mixture_and_proposal_require_a_strict_gain_and_unique_first(monkeypatch):
    v, m, a = case()
    g = torch.tensor([[-0.15, 0.35], [0.1, 0.2]])
    assert torch.allclose(mix(g, torch.tensor([0.5, 1.0])), torch.tensor([0.1, 0.2]))
    scores = [float(x == m) for x in v.actions]
    tied = [1.0] * len(scores)
    assert contest.reconsider(None, v, tied) is tied
    assert contest.assess(None, v, a) is None
    assert contest.assess(None, replace(v, actions=(m,)), m) is None
    net = SimpleNamespace(
        contest_margin=0.05, formation=None, habit=None, contest=lambda x: g[:1]
    )

    def prediction(prob):
        q = MINES[:, m[1]].double()
        return prob * q / q.sum() + (1 - prob) * (1 - q) / (1 - q).sum()

    for prob, expected in ((0.3, m), (0.8, a)):
        monkeypatch.setattr(contest, "forecast", lambda *_, prob=prob: prediction(prob))
        assert best(v, contest.reconsider(net, v, scores)) == expected
    monkeypatch.setattr(
        contest, "assess", lambda *_: contest.Estimate(a, 0.4, -0.15, 0.35, 0.05)
    )
    assert contest.reconsider(net, v, scores) is scores
    net.contest_margin = 0
    assert best(v, contest.reconsider(net, v, scores)) == a
    assert best(v, scores) == m


def test_must_keep_winning_line_and_every_defensive_proof(monkeypatch):
    v, m, a = case()
    g = Guard(v, Evidence(v.history))
    with monkeypatch.context() as patch:
        patch.setattr(contest, "prove", lambda *_: (3, [m]))
        assert not contest.allowed(v, g, m, a)
    with monkeypatch.context() as patch:
        patch.setattr(contest, "terminal_moves", lambda *_: ({m}, set(), set()))
        assert not contest.allowed(v, g, m, a)
    monkeypatch.setattr(contest, "permit", lambda *_: True)
    for depth in [1, 2, 3]:

        def check(self, moves, d, hold, depth=depth):
            return set(moves) & {m} if hold and d == depth else set()

        monkeypatch.setattr(Defence, "check", check)
        assert not contest.allowed(v, g, m, a)


def test_checkpoint_validation():
    weights = Contest().state_dict()
    frozen = restore_into(Contest(), weights)
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    weights["net.0.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="parameter"):
        restore_into(Contest(), weights)
    baseline = torch.load(
        ROOT / "junqi/web/tactic010.pt", map_location="cpu", weights_only=True
    )
    with pytest.raises(ValueError, match="054H"):
        Search(dict(baseline, contest055=weights))


def test_frozen_models_separate_similar_mine_forecasts():
    files = [ROOT / "experiments" / x for x in ("054H.pt", "055.pt")]
    if not all(p.exists() for p in files):
        pytest.skip("optional paired critic weights")
    torch.set_num_threads(1)
    old, new = map(load_actor, files)
    assert old.search.contest is None
    for name, row in CASES.items():
        v, m, a = case(name)
        first, estimate, changed, _ = inspect(v, old, new)
        assert (first, estimate.move) == (m, a)
        assert 0.42 < estimate.p < 0.44
        assert changed == row["changed"]
        assert estimate.empty < 0 < estimate.mined


def test_proposals_precede_outcomes_and_each_target_rank_is_counted_once():
    from junqi.envs.game import Memory
    from junqi.search.sampling import opening
    from scripts.contest_examples import openings

    v, m, _a = case()
    b, _ = next(alternate(v, Random(5169)))
    events = [[*e[:4], *e[5:]] for e in v.history]
    decisions = []
    for board in (b, swap_mine(b, v, m[1])):
        sim = Simulation(board, v.history)
        sim.move(m)
        mem = Memory(opening(v), 0, events[0][0])
        rows = list(openings(mem, [*events, *sim.prefix]))
        assert rows
        keys = [(x[2][1], x[1].board[x[2][0]]) for x in rows]
        assert len(set(keys)) == len(keys)
        decisions.append(rows)
    assert decisions[0] == decisions[1]


def test_zero_margin_and_probability_controls_are_distinct():
    from scripts.contest_sensitivity import potential, select

    v, m, a = case()
    assert potential(v, m) and potential(v, a)
    assert not potential(replace(v, moved=(True,) * 60), m)
    for gain, p, modes in [
        (0, 0.2, {"always"}),
        (0.04, 0.2, {"always", "positive"}),
        (-0.1, 0.6, {"always", "mine40"}),
        (0.08, 0.6, {"055", "positive", "mine40", "always"}),
    ]:
        item = contest.Estimate(a, p, 0, 0, gain)
        for mode in ("055", "positive", "mine40", "always"):
            assert select(m, None, mode) == m
            assert select(m, item, mode) == (a if mode in modes else m)


def test_sampled_armies_reuse_public_prefix_and_respect_strata():
    from scripts.contest_probe import batches

    path = ROOT / "experiments" / "055.pt"
    if not path.exists():
        pytest.skip("optional paired critic weights")
    torch.set_num_threads(1)
    v, m, a = case()
    engine = load_actor(path).search
    groups = list(batches(engine, v, (m, a), 2, 135))
    assert len(groups) >= 2 and sum(g.mass for g, _ in groups) == pytest.approx(1)
    for g, boards in groups:
        n = 0
        for b in boards:
            assert (b[m[1]] == -11) == g.mine
            assert Simulation(b, v.history).decision() == v
            n += 1
        assert n == 24


def test_positive_requires_contest_and_keeps_exact_weights():
    baseline = torch.load(
        ROOT / "junqi/web/tactic010.pt", map_location="cpu", weights_only=True
    )
    for val in (True, 1, None):
        with pytest.raises(ValueError, match="055 critic"):
            Search(dict(baseline, positive055=val))
    files = [ROOT / "experiments" / x for x in ("055.pt", "055P.pt")]
    if not all(f.exists() for f in files):
        pytest.skip("optional threshold comparison")
    torch.set_num_threads(1)
    main, positive = map(load_actor, files)
    assert (main.search.contest_margin, positive.search.contest_margin) == (0.05, 0)
    for x, y in zip(
        main.search.contest.parameters(),
        positive.search.contest.parameters(),
        strict=True,
    ):
        assert torch.equal(x, y)
    v, m, a = case("general")
    scores = [float(x == m) for x in v.actions]
    assert best(v, contest.reconsider(main.search, v, scores)) == m
    assert best(v, contest.reconsider(positive.search, v, scores)) == a


def test_camp_opens_rail_and_plan_rechecks_the_reply(monkeypatch):
    from junqi.envs.game import reconstruct
    from scripts.contest_route import detour, follow

    row = json.loads(Path(__file__).with_name("contest_route.json").read_text())
    v = observe(row)
    assert (33, 8) not in v.actions
    assert detour(v, (9, 8)) == (9, 13)
    assert detour(v, (9, 13)) is None
    assert detour(replace(v, quiet=24), (9, 8)) is None
    events = row["events"] + [[0, 9, 13, 0, -1, -1], [1, 40, 46, 0, -1, -1]]
    current = reconstruct([0] * 30 + row["own"], 0, row["first"], events)
    assert (33, 8) in current.actions and (13, 8) in current.actions
    assert detour(current, (13, 8)) is None
    assert follow(None, current, 13, 8, (33, 8)) is None
    q = MINES[:, 8].double()
    monkeypatch.setattr(contest, "forecast", lambda *_: q / q.sum())
    net = SimpleNamespace(
        contest=lambda x: torch.zeros((1, 2)), formation=None, habit=None
    )
    assert follow(net, current, 13, 8, (13, 8)).move == (33, 8)
    assert follow(net, replace(current, quiet=24), 13, 8, (13, 8)) is None


def test_two_step_plan_preserves_frozen_observation():
    from scripts.contest_route import detour

    v = observe(json.loads(Path(__file__).with_name("contest_route.json").read_text()))
    boards = list(alternate(v, Random(6193)))
    assert len(boards) >= 2
    assert all(view == v and detour(view, (9, 8)) == (9, 13) for _, view in boards)


def test_route_requires_matching_past_choice(monkeypatch):
    from junqi.envs.game import reconstruct
    from junqi.search.route import previous, recommendation

    row = json.loads(Path(__file__).with_name("contest_route.json").read_text())
    before = observe(row)
    events = row["events"] + [[0, 9, 13, 0, -1, -1], [1, 40, 46, 0, -1, -1]]
    now = reconstruct([0] * 30 + row["own"], 0, row["first"], events)
    assert previous(now) == before
    q = MINES[:, 8].double()
    monkeypatch.setattr(contest, "forecast", lambda *_: q / q.sum())
    net = SimpleNamespace(
        contest=lambda x: torch.zeros((1, 2)), formation=None, habit=None
    )
    assert recommendation(before, (9, 8), net, None) == (9, 13)
    assert recommendation(
        now, (13, 8), net, lambda v: (9, 8) if v == before else None
    ) == (33, 8)
    assert recommendation(now, (13, 8), net, lambda _: (9, 13)) is None
    assert recommendation(now, (13, 8), net, lambda _: None) is None


def test_route_reproduces_both_turns_under_masked_reconstruction():
    from junqi.envs.game import reconstruct
    from scripts.safe_replay import invariant

    files = [ROOT / "experiments" / x for x in ("055.pt", "055R.pt")]
    if not all(f.exists() for f in files):
        pytest.skip("optional two-turn route")
    row = json.loads(Path(__file__).with_name("contest_route.json").read_text())
    before = observe(row)
    now = reconstruct(
        [0] * 30 + row["own"],
        0,
        row["first"],
        row["events"] + [[0, 9, 13, 0, -1, -1], [1, 40, 46, 0, -1, -1]],
    )
    torch.set_num_threads(1)
    old, new = map(load_actor, files)
    for v, m, a in [(before, (9, 8), (9, 13)), (now, (13, 8), (33, 8))]:
        assert best(v, invariant(new, v, Random(55891))) == a
        assert best(v, invariant(old, v, Random(55891))) == m


def test_route_is_opt_in_and_separate_from_the_zero_margin_control():
    base = torch.load(
        ROOT / "junqi/web/tactic010.pt", map_location="cpu", weights_only=True
    )
    for flag in (True, None, 1):
        with pytest.raises(ValueError, match="055 control"):
            Search(dict(base, camp_route055=flag))
