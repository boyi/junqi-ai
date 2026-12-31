"""Regress information flow, score orientation and per-seat state without trained files."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.position_value import features
from junqi.search import outlook as o
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.response import Challenge
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation
from scripts.recall_trial import verify


def source(name="18"):
    row = json.loads(Path(__file__).with_name("counterplay_views.json").read_text())[
        name
    ]
    events = row["events"]
    args = [0] * 30 + row["own"], 0, events[0][0], events
    return args, tuple(row["old"]), tuple(row["alt"])


def sample(v, cell, rank):
    e = Evidence(v.history)
    b = opening(v)
    draw = Sampler(e, [[1] * 12 for _ in ORIGINS]).draw(
        Random(85), fixed={e.at[cell]: rank}
    )
    for i, r in draw.items():
        b[i] = -r
    return b


def test_allocation_covers_rare_ranks_without_inflating_their_mass():
    p = {2: 0.001, 4: 0.009, 8: 0.99}
    assert o.allocation(p, 8) == {2: 1, 4: 1, 8: 6}
    a, b = o.Estimate(0, 1), o.Estimate(1, 0)
    x = o.Pair(2, 0.01, a, b, ())
    y = o.Pair(8, 0.99, b, a, ())
    assert o.difference([x, y]) == pytest.approx((-0.98, 0.98))
    with pytest.raises(ValueError):
        o.difference([y])
    for invalid, n in (
        (p, 2),
        (p, 3.5),
        ({2: 0, 4: 1}, 2),
        ({2: float("nan")}, 1),
        ({2: 0.5}, 3),
    ):
        with pytest.raises(ValueError):
            o.allocation(invalid, n)


@pytest.mark.parametrize(
    "delta,allowed",
    [
        ((0.0, 0.0), []),
        ((0.1, -0.1), ["direct"]),
        ((-0.1, 0.2), ["reply", "blend"]),
        ((0.1, 0.2), list(o.MODES)),
        ((0.4, -0.2), ["direct", "blend"]),
    ],
)
def test_advantage_or_tie(delta, allowed):
    x = o.Estimate(*delta)
    assert [k for k in o.MODES if x.prefer(k)] == allowed
    with pytest.raises(ValueError):
        x.prefer("peek")


@pytest.mark.parametrize("rank", [2, 7, 9, 10])
def test_each_leaf_equals_independent_private_replay(rank):
    args, a, m = source()
    v = reconstruct(*args)
    b = sample(v, a[1], rank)
    for action in (a, m):
        seen = []

        def reply(u, seen=seen):
            seen.append(u)
            return u.actions[0]

        (direct, away), line = o.branch(b, v, action, reply)
        assert len(line) == 2
        first = args[2]
        own = Memory(private_setup(b, 0), 0, first)
        opp = Memory(private_setup(b, 1), 1, first)
        for e in [*args[3], line[0]]:
            own.push(e)
            opp.push(e)
        assert direct == features(own.board, own.history, own.quiet)
        assert seen == [opp.decision()]
        assert all(z >= 0 or z in (-12, -13) for z in seen[0].board)
        opp.push(line[1])
        assert away == features(opp.board[::-1], opp.history, opp.quiet)


def test_reply_cannot_see_an_unrevealed_swap_in_our_army():
    args, a, _ = source()
    v = reconstruct(*args)
    b = sample(v, a[1], 2)
    untouched = [
        i
        for i in range(30, 55)
        if 2 <= b[i] <= 8 and i != a[0] and all(i not in e[1:3] for e in v.history)
    ]
    i, j = next((i, j) for i in untouched for j in untouched if b[i] != b[j])
    seen = []

    def reply(u):
        seen.append(u)
        return u.actions[0]

    o.branch(b, v, a, reply)
    b[i], b[j] = b[j], b[i]
    other = reconstruct(private_setup(b, 0), *args[1:])
    assert v != other
    o.branch(b, other, a, reply)
    assert len(seen) == 2 and seen[0] == seen[1]


def test_terminal_flag_skips_reply_and_estimator():
    data = json.loads(Path(__file__).with_name("last_chance_view.json").read_text())
    events = data["events"]
    v = reconstruct([0] * 30 + data["own"], 0, events[0][0], events)
    b = sample(v, 1, 12)
    row, trace = o.branch(b, v, (6, 1), lambda _: pytest.fail("replied after win"))
    assert len(trace) == 1 and row == (1, 1)
    assert o.resolve([], [row]) == [(1, 1)]


def test_only_nonterminal_away_estimate_is_inverted(monkeypatch):
    def predict(nets, x):
        assert x.tolist() == [[1], [2], [3]]
        return torch.tensor([[0.2, 0.8, 0.4], [0.6, 0.6, 0.8]]), None

    monkeypatch.setattr(o.position_net, "predict", predict)
    a, b, c = o.resolve([], [([1], [2]), (0.5, 0.5), ([3], 0)])
    assert a == pytest.approx((0.4, 0.3))
    assert b == (0.5, 0.5)
    assert c == pytest.approx((0.6, 0))


def test_no_unmasked_or_unrelated_comparisons():
    args, a, m = source()
    v = reconstruct(*args)
    board = list(v.board)
    board[a[1]] = -7
    with pytest.raises(ValueError, match="unmasked"):
        o.compare(None, [], [], replace(v, board=board), a, m)
    for pair in ((a, a), (m, a), (a, (10, 10))):
        with pytest.raises(ValueError, match="attack"):
            o.compare(None, [], [], v, *pair)
    with pytest.raises(ValueError, match="mode"):
        o.OutlookPlayer(None, None, None, None, mode="oracle")


def test_all_strata_are_paired_rotatable_and_repeatable(monkeypatch):
    args, a, m = source()
    v = reconstruct(*args)

    def uniform(*args):
        return torch.full((len(ORIGINS), 12), 1 / 12)

    monkeypatch.setattr(o.ambush, "evidence", uniform)
    monkeypatch.setattr(o, "evidence", uniform)
    monkeypatch.setattr(o, "probabilities", lambda _, u: [1] * len(u.actions))

    def values(_, x):
        return (x[:, 3] * 0.25 + 0.2).unsqueeze(0), None

    monkeypatch.setattr(o.position_net, "predict", values)

    def ranks(x):
        return (torch.arange(10).float().unsqueeze(0), None)

    def run(u, _):
        return o.compare(None, [ranks], None, u, a, m)

    expected = run(v, None)
    verify(v, None, expected, policy=run)
    worlds = o.draws(None, [ranks], v, a, o.DRAWS, o.SEED)
    assert len(worlds) == o.DRAWS
    assert worlds != o.draws(None, [ranks], v, a, o.DRAWS, o.SEED + 1)
    assert {r for r, w, b in worlds} == supported(Evidence(v.history))[a[1]]
    for (r, w, b), pair in zip(worlds, expected[1], strict=True):
        assert (r, w) == (pair.rank, pair.mass)
        for action, line in zip((a, m), pair.lines, strict=True):
            sim = Simulation(b, v.history)
            assert sim.decision() == v
            assert sim.game.get_global_state()[0][a[1]] == -r
            sim.move(action)
            sim.move(sim.decision().actions[0])
            assert sim.prefix == line


@pytest.mark.parametrize("side", [0, 1])
def test_rejected_offer_consumes_budget_and_veto_precedes_estimation(monkeypatch, side):
    args, a, m = source()
    q = Challenge(m, True, ((True,) * 3,) * 2, (0.0,) * 2, (0.0,) * 2)
    agent = object.__new__(o.OutlookPlayer)
    agent.actor = agent.rankers = agent.nets = agent.values = None
    agent.mode = "blend"
    monkeypatch.setattr(o, "decide", lambda *x: (a, None if x[-1] else q))
    own, _, first, events = args
    if side:
        own = own[::-1]
        events = [
            [
                1 - p,
                *rotate((i, j), 1),
                k,
                59 - y if y >= 0 else -1,
                59 - x if x >= 0 else -1,
            ]
            for p, i, j, k, x, y in events
        ]
    current = (own, side, first ^ side, events)
    assert agent.forecast(reconstruct(*current), a, q._replace(safe=False)) is None
    assert agent.step(*current, True) == (rotate(a, side), True)
    for delta, move in [((0.02, -0.03), a), ((0.1, -0.01), m)]:
        monkeypatch.setattr(o, "compare", lambda *args, d=delta: (o.Estimate(*d), ()))
        assert agent.step(*current) == (rotate(move, side), True)


def test_joint_prediction_shapes_and_terminal_points(tmp_path):
    from junqi.models import duplex as d
    from scripts.fit_duplex import train

    torch.set_num_threads(1)
    x = torch.randn(12, 2, d.WIDTH)
    y = torch.rand(12, 3)
    state = train(x, y, 1087)
    path = tmp_path / "trial.pt"
    torch.save({"states": [state] * 3, "seeds": d.SEEDS}, path)
    nets = d.load(path)
    p, losses = d.predict(nets, x)
    assert p.shape == (12,) and losses.shape == (12, 2)
    assert torch.isfinite(losses).all() and ((p > 0) & (p < 1)).all()
    with pytest.raises(ValueError):
        d.predict(nets, x[:, 0])
    row = x[0].tolist()
    delta, pts = d.estimate(nets, [(1, 1), row, (row[0], 0), (0.5, 0.5)], [0.25, 0.75])
    assert pts == pytest.approx([1, float(p[0]), 0, 0.5])
    assert delta == pytest.approx(0.25 * (float(p[0]) - 1) + 0.375)
    with pytest.raises(ValueError):
        d.estimate(nets, [row], [1])


def test_joint_forecast_matches_simulated_trace_and_detects_tampering(monkeypatch):
    from junqi.models import duplex as d
    from scripts.duplex_trial import pair

    args, a, m = source()
    v = reconstruct(*args)
    agent = object.__new__(d.DuplexPlayer)
    agent.actor = None
    agent.nets = [lambda x: (torch.zeros(1, 10), None)]
    agent.critic = [d.Duplex()]

    def uniform(*args):
        return torch.full((len(ORIGINS), 12), 1 / 12)

    monkeypatch.setattr(o.ambush, "evidence", uniform)
    monkeypatch.setattr(o, "evidence", uniform)
    monkeypatch.setattr(d, "probabilities", lambda _, u: [1] * len(u.actions))
    q = Challenge(m, True, ((True,) * 3,) * 2, (0.0,) * 2, (0.0,) * 2)

    def run(u, _):
        return agent.forecast(u, a, q)

    val = run(v, None)
    verify(v, None, val, policy=run)
    rows = []
    for r, w, b in o.draws(None, agent.nets, v, a, o.DRAWS, o.SEED):
        lines = [o.branch(b, v, z, lambda u: u.actions[0])[1] for z in (a, m)]
        rows.append({"rank": r, "mass": w, "lines": lines})
    z = {"old": a, "proposal": {"move": m}, "pairs": rows}
    assert pair(agent, v, z)[0] == val
    rows[0]["lines"].reverse()
    with pytest.raises(ValueError):
        pair(agent, v, z)
