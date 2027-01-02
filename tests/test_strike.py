"""A bomb leaves E5. Only the referee knows if the advance is genuine."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.models import strike
from junqi.search import advance140
from junqi.search import strike as policy
from junqi.search.evidence import Evidence
from scripts import strike_audit, strike_bluff, strike_fit, strike_rows, strike_trial
from scripts.branch_audit import unchanged


# 172 game ten, player one. No opposing formation, result or suffix.
def case(key):
    half, h = json.loads(Path(__file__).with_name("strike_cases.json").read_text())[key]
    return [0] * 30 + half, h


OWN, H = case("defuse")
OLD, NEW = (44, 39), (33, 39)
V = reconstruct(OWN, 0, 0, H)


def prob(rank, p=1.0):
    row = [0.0] * 12
    row[rank - 1] = p
    row[8] = 1 - p
    return tuple(row)


@pytest.fixture
def mock(monkeypatch):
    monkeypatch.setattr(
        strike,
        "belief",
        lambda *args: {
            39: {10: 0.96, 2: 0.04},
            **{k: {1: 1.0} for k in args[-1] if k != 39},
        },
    )
    return fake(OLD)


def test_frozen_model_and_input_support(mock):
    rows = strike.targets(mock.actor.search, V, OLD)
    x, p = rows[39]
    assert len(x) == 66
    assert Evidence(V.history).at[39] == 24
    model = strike.Model.load()
    adjusted = model.predict(rows[39])
    assert sum(adjusted) == pytest.approx(1)
    assert [i + 1 for i, r in enumerate(adjusted) if r] == [2, 10]
    assert adjusted[9] > 0.75
    zero = strike.Model(((0,) * len(x),) * 12)
    assert zero.predict((x, p)) == pytest.approx(p)
    with pytest.raises(ValueError):
        strike.Model(((1,) * 65,) * 12)
    with pytest.raises(ValueError):
        zero.predict((x, (0,) * 12))
    with pytest.raises(ValueError):
        model.predict((x[:-1], p))


def test_no_rank_access_and_limits(mock):
    b = list(V.board)
    b[39] = -10
    for rank in (-10, -5):
        b[39] = rank
        with pytest.raises(ValueError, match="unmasked"):
            policy.consider(replace(V, board=tuple(b)), OLD)
        with pytest.raises(ValueError, match="unmasked"):
            strike.targets(None, replace(V, board=tuple(b)), OLD)
    with pytest.raises(ValueError):
        strike.targets(None, V, NEW)
    late = replace(V, history=V.history * 4)
    assert policy.consider(V, OLD) and not policy.consider(late, OLD)
    assert not policy.consider(V, NEW)
    assert not policy.consider(replace(V, actions=(OLD,)), OLD)
    assert not policy.consider(replace(V, actions=((44, 3), (33, 3))), (44, 3))
    assert strike.targets(None, replace(V, actions=((44, 3),)), (44, 3)) == {}


def test_retain_last_engineer_and_screen():
    assert policy.propose(V, OLD, {39: prob(10, 0.75)}) == (NEW, "defuse")
    assert not policy.propose(V, OLD, {39: prob(10, 0.749)})
    b = tuple(r if r != 1 or i == 33 else 2 for i, r in enumerate(V.board))
    assert not policy.shortlist(
        replace(V, board=b, actions=(OLD, NEW)), OLD, {39: prob(10)}
    )
    b = list(V.board)
    b[33] = 6
    w = replace(V, board=tuple(b), actions=(OLD, NEW))
    assert policy.shortlist(w, OLD, {39: prob(5, 0.80)}) == [(NEW, "capture")]
    assert not policy.shortlist(w, OLD, {39: prob(6)})
    assert not policy.shortlist(w, OLD, {39: prob(10)})


def test_defence_veto_and_better_target(monkeypatch):
    monkeypatch.setattr(policy.pursuit, "screen", lambda *a, **kw: set())
    assert not policy.propose(V, OLD, {39: prob(10)})
    w = replace(V, actions=(OLD, (44, 49)))
    rows = {39: prob(3, 0.75), 49: prob(7)}
    assert policy.shortlist(w, OLD, rows) == [((44, 49), "retarget")]
    assert not policy.shortlist(w, OLD, {**rows, 39: prob(4, 0.74)})
    assert not policy.shortlist(w, OLD, {**rows, 49: prob(10)})


def test_bomb_and_imitation_are_indistinguishable(mock):
    boards = [army(V, i) for i in range(128)]
    variants = strike_bluff.variants(V, 39, boards, 3)
    player = policy.Player(mock, strike.Model.load())
    for bomb, decoy in variants:
        assert bomb[24] == -10 and decoy[24] == -5
        assert sum(x != y for x, y in zip(bomb, decoy, strict=True)) == 2
        for b in (bomb, decoy):
            for args in unchanged(V, b, 0, H):
                m, post = player.step(*args)
                assert rotate(m, args[1]) == NEW and post == policy.State(changed=True)
    with pytest.raises(ValueError):
        strike_bluff.variants(V, 39, [variants[0][0]] * 5, 2)


def test_honours_existing_and_new_plans_and_stops_once(mock):
    player = policy.Player(mock, strike.Model.load())
    plan = advance140.State(early=True)
    assert player.step(OWN, 0, 0, H, policy.State(plan))[0] == OLD
    assert player.step(OWN, 0, 0, H, policy.State(changed=True)) == (
        OLD,
        policy.State(changed=True),
    )
    wrapped = SimpleNamespace(step=lambda *args: (OLD, plan))
    assert policy.Player(wrapped, None).step(OWN, 0, 0, H) == (OLD, policy.State(plan))
    assert list(
        strike_trial.offers(
            mock.actor.search, player.model, OWN, 0, H + [[0, *OLD, 3, -1, -1]]
        )
    )[-1] == (10, NEW, "defuse")


def test_fit_and_target_scoring(tmp_path):
    rows = [
        {"x": [1, 0], "p": prob(10, 0.5), "rank": i, "group": "172"}
        for i in (2, 10, 10)
    ]
    with pytest.raises(ValueError):
        strike_fit.build(rows)
    with pytest.raises(ValueError):
        list(strike_rows.source([], "past"))
    with pytest.raises(ValueError):
        strike_bluff.report([])
    metrics = strike_audit.metrics([(prob(10, 0.8), 10), (prob(10, 0.8), 9)])
    assert metrics["exact"] == metrics["right_bomb"] == 1
    assert metrics["likely_bomb"] == 2
    rows[0]["rank"] = 9
    fit = strike_fit.fit(strike_fit.data(rows), 4)
    assert torch.isfinite(fit).all() and fit[9, 0] > fit[8, 0]
    path = tmp_path / "short"
    path.write_text("")
    with pytest.raises(ValueError):
        list(strike_rows.read(path, "fresh"))


def finished(board, m):
    from junqi._engine import Game

    env = Game(board, 0)
    h = []
    for e in H:
        assert env.step(tuple(e[1:3])) == e
        h.append(e)
    h.append(env.step(m))
    while not env.is_terminal():
        h.append(env.step(env.get_legal_actions()[0]))
    return h, (env.get_rewards()[0] + 1) / 2


def test_actual_trade_and_incomplete_branch(mock):
    from scripts import strike_report as report

    board = strike_bluff.variants(V, 39, [army(V, i) for i in range(64)], 1)[0][0]
    h, y = finished(board, OLD)
    line, z = finished(board, NEW)
    before = report.trace(board, 0, h, y, len(H), 44)
    assert before["spent"] == 11 and before["trade"] == 10 and before["active"]
    with pytest.raises(ValueError, match="terminal"):
        report.trace(board, 0, h[:-1], y, len(H), 44)
    g = {
        "group": "172",
        "game": 10,
        "side": 1,
        "first": 0,
        "board": board,
        "events": h,
        "score": y,
    }
    row = {
        "key": ["172", 10, 1, 0],
        "score": z,
        "base": y,
        "ply": len(H),
        "suffix": line[len(H) :],
        "kind": "defuse",
    }

    def verify(r):
        return report.check(g, r, mock.actor.search, strike.Model.load())

    data = verify(row)
    assert data["before"] == before and data["after"]["attacker"] == 1
    assert data["after"]["counts"]["lost_engineer"] >= 1
    assert data["after"].get("spent", 100) > 11
    with pytest.raises(ValueError, match="wrong choice"):
        verify(dict(row, kind="retarget"))
    with pytest.raises(ValueError, match="unmatched"):
        verify(dict(row, key=row["key"][::-1]))
    with pytest.raises(ValueError, match="unreported"):
        verify({"key": row["key"], "score": y, "base": y})


def test_cannot_certify_a_missed_proposal(mock, monkeypatch):
    from scripts import strike_report as report

    board = army(V, 0)
    h, y = finished(board, OLD)
    g = {
        "group": "172",
        "game": 10,
        "side": 1,
        "first": 0,
        "board": board,
        "events": h,
        "score": y,
    }
    row = {"key": ["172", 10, 1, 0], "base": y, "score": y, "blocked": True}
    monkeypatch.setattr(strike_trial, "audit", lambda *a: (len(H), "defuse"))
    with pytest.raises(ValueError, match="intervention"):
        report.check(g, row, mock.actor.search, strike.Model.load(), object())


def test_elsewhere_policy_moves_an_officer_across_seats(monkeypatch):
    from junqi.search import strike_elsewhere as elsewhere

    # 172 game seven. The officer in C2 can leave camp to attack D2.
    own, h = case("elsewhere")
    v = reconstruct(own, 0, 0, h)
    old = (37, 32)
    a = (11, 16)
    allowed = elsewhere.attacks(v, old)
    assert a in allowed and (31, 32) not in allowed

    def uniform(search, v, ev, known):
        return {j: {min(rs): 1.0} for j, rs in known.items()}

    monkeypatch.setattr(elsewhere, "belief", uniform)
    assessments = elsewhere.assess(None, v, old)
    assert any((x, y) == a and score == 1 for score, _, _, x, y in assessments)
    monkeypatch.setattr(elsewhere, "assess", lambda *_: [(0.65, 0.98, 0.33, 11, 16)])
    assert elsewhere.propose(None, v, old, 0.749) is None
    assert elsewhere.propose(None, v, old, 0.75) == (a, "elsewhere")
    monkeypatch.setattr(strike, "targets", lambda *_: {32: ([0] * 66, prob(5, 0.86))})
    player = policy.Player(fake(old), strike.Model(((0,) * 66,) * 12), True)
    protected = policy.Player(player.base, player.model, elsewhere=True, protect=True)
    assert {31, 33} <= elsewhere.conceded(v, old, a)
    for seed in range(3):
        b = army(v, seed)
        for args in unchanged(v, b, 0, h):
            assert player.step(*args) == (
                rotate(a, args[1]),
                policy.State(changed=True),
            )
            assert protected.step(*args) == (
                rotate(old, args[1]),
                policy.State(declined=True),
            )
    monkeypatch.setattr(elsewhere, "conceded", lambda *_: set())
    assert protected.step(own, 0, 0, h) == (a, policy.State(changed=True))
    assert protected.step(own, 0, 0, h, policy.State(declined=True)) == (
        old,
        policy.State(declined=True),
    )
    monkeypatch.setattr(elsewhere, "assess", lambda *_: [(0.64, 0.99, 0.35, 11, 16)])
    assert elsewhere.propose(None, v, old, 1.0) is None


def test_counterattack_costs_are_not_clipped_or_counted_through_a_turn(monkeypatch):
    from junqi.search import strike_elsewhere as elsewhere

    b = [0] * 60
    b[34] = 8
    b[29] = b[24] = b[28] = b[27] = -1
    guard = SimpleNamespace(possible=b)
    rows = {i: {7: 0.1, 8: 0.1, 9: 0.75, 10: 0.05} for i in (24, 28, 27)}
    monkeypatch.setattr(
        elsewhere, "moves", lambda *_: [(24, 29), (28, 29), (27, 29), (27, 34)]
    )
    assert elsewhere.exposure(guard, rows, (34, 29)) == pytest.approx(1.8)
    assert guard.possible[34] == 8 and guard.possible[29] == -1


def test_quiet_reviews_use_only_matching_histories(monkeypatch):
    from scripts import strike_quiet as quiet

    def choose(v):
        assert all(r >= 0 or r in (-12, -13) for r in v.board)
        return v.actions[0]

    b = army(V, 10)
    args = (choose, V, b, 0, H, OLD)
    y, line = quiet.play(*args, 0)
    assert (y, line) == quiet.play(*args, 1)
    assert line[0][1:3] == list(OLD)
    with pytest.raises(ValueError, match="different view"):
        quiet.play(choose, replace(V, quiet=68), b, 0, H, OLD, 0)
    monkeypatch.setattr(quiet, "neural_prior", lambda a, v: [1.0] * len(v.actions))
    monkeypatch.setattr(quiet, "screen", lambda v, m, options, **k: set(options))
    alt = quiet.quiet(None, V, OLD)
    assert alt in V.actions and V.board[alt[0]] != 10 and not V.board[alt[1]]
    dummy = SimpleNamespace(actor=None, base=SimpleNamespace(nets=None))
    monkeypatch.setattr(quiet.paired_reserve, "sample", lambda *a, **kw: [b])
    assert quiet.evaluate(dummy, V, 0, H, OLD)[0][0][0] == y
    monkeypatch.setattr(quiet, "screen", lambda *a, **kw: set())
    assert quiet.evaluate(dummy, V, 0, H, OLD) == []


def test_distinct_policy_records_cannot_be_mixed():
    from scripts import strike_report as report

    with pytest.raises(ValueError, match="different policy"):
        report.check({}, {"elsewhere": True}, None, None)


def test_unknown_or_equal_intruder_is_not_a_guaranteed_capture(monkeypatch):
    from junqi.search import strike_elsewhere as elsewhere

    own, h = case("elsewhere")
    v = reconstruct(own, 0, 0, h)
    old, a = (37, 32), (11, 16)
    for ranks in ({1, 9}, {4, 10}, {11, 12}):
        monkeypatch.setattr(elsewhere, "supported", lambda *_, r=ranks: {32: r})
        assert not elsewhere.conceded(v, old, a)
    with pytest.raises(ValueError):
        elsewhere.conceded(v, old, (31, 32))
    with pytest.raises(ValueError):
        policy.Player(None, None, protect=True)


def test_alternative_contact_accounts_for_mines_and_exchanges():
    from scripts.strike_probe import can_take

    assert can_take([9, 1], 11)
    assert not can_take([9], 11)
    assert not can_take([1, 9], 10)
    assert not can_take([3, 4], 4)
    assert can_take([3, 5], 4)
