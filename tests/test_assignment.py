"""A replacement can expose a second bomb, even on an initially blocked rail."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.models import assignment as value
from junqi.search import advance140, strike
from junqi.search import assignment as policy
from scripts import assignment_case, assignment_trial
from scripts import assignment_report as report
from scripts.branch_audit import unchanged


def case(name):
    half, h = json.loads(Path(__file__).with_name("assignment_cases.json").read_text())[
        name
    ]
    own = [0] * 30 + half
    return own, h, reconstruct(own, 0, 0, h)


OWN, H, V = case("45")
M, ALT = (35, 30), (36, 30)
W = value.Model((6000, 0, 0, 0, 0, 0, 0))


@pytest.fixture
def uniform(monkeypatch):
    def belief(_search, _v, _ev, known):
        return {i: {r: 1 / len(rs) for r in rs} for i, rs in known.items()}

    monkeypatch.setattr(value, "belief", belief)


def test_rail_opens_only_after_both_pieces_leave():
    assert (35, 20) not in V.actions
    assert policy.coverage(V, M) == set()
    assert policy.coverage(V, ALT) == {20}
    assert policy.swap(V, M) == (ALT, "more")
    assert policy.swap(V, ALT) == (M, "less")
    late = replace(V, history=V.history * 20)
    assert not policy.swap(late, M)
    with pytest.raises(ValueError):
        policy.coverage(late, M)
    assert not policy.swap(replace(V, actions=(M,)), M)
    assert list(assignment_trial.offers(OWN, 0, H + [[0, *M, 3, -1, -1]])) == [
        (2, ALT, "more")
    ]


def test_retarget_preserves_g4_and_comparison_is_partial(monkeypatch):
    _own, h, v = case("177")
    original, target, alternative = assignment_case.EXPECTED
    assert policy.coverage(v, original) == {30}
    assert policy.coverage(v, target) == {5}
    assert policy.coverage(v, alternative) == {33}
    assert not policy.swap(v, target)
    other = (target, "retarget")
    assert policy.relay(v, original, other) == (alternative, "relay")
    assert policy.relay(v, original, (target, "capture")) == (target, "capture")
    monkeypatch.setattr(strike, "alternative", lambda *_: other)
    player = policy.Player(fake(original), "relay", object())
    for args in unchanged(v, army(v, 3), 0, h):
        move, state = player.step(*args)
        assert rotate(move, args[1]) == alternative
        assert state == strike.State(changed=True)
    monkeypatch.setattr(policy.pursuit, "screen", lambda *a, **kw: set())
    assert policy.relay(v, original, other) == other
    assert not policy.swap(V, M)


def test_reject_unmasked_and_unrelated_moves(uniform):
    b = list(V.board)
    b[20] = -9
    bad = replace(V, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        policy.swap(bad, M)
    with pytest.raises(ValueError, match="unmasked"):
        value.features(None, bad, M, ALT, "more")
    with pytest.raises(ValueError):
        value.features(None, V, M, (35, 20), "more")
    with pytest.raises(ValueError):
        value.features(None, V, M, (35, 30), "less")
    with pytest.raises(ValueError):
        policy.Player(fake(M), "value")
    with pytest.raises(ValueError):
        policy.Player(fake(M), "invalid")


def test_contrast_sign_and_threat(uniform):
    x = value.features(None, V, M, ALT, "more")
    assert x[:3] == (1, 1, -1)
    assert x[5] > 0
    assert value.features(None, V, ALT, M, "less") == tuple(-t for t in x)
    assert W.accept(x) and not W.accept([-t for t in x])
    assert not value.Model((5000, 0, 0, 0, 0, 0, 0)).accept(x)
    with pytest.raises(ValueError):
        value.Model((0,) * 6)
    with pytest.raises(ValueError):
        W.gain(x[:-1])


def test_private_arms_seats_and_plans(uniform):
    for mode, expected in (("more", ALT), ("less", M), ("both", ALT), ("value", ALT)):
        candidate = policy.Player(fake(M), mode, W)
        for i in range(4):
            for args in unchanged(V, army(V, i), 0, H):
                move, state = candidate.step(*args)
                assert rotate(move, args[1]) == expected
                assert state == strike.State(changed=expected == ALT)
        plan = advance140.State(early=True)
        for state in (
            strike.State(plan),
            strike.State(changed=True),
            strike.State(declined=True),
        ):
            move, post = candidate.step(OWN, 0, 0, H, state)
            assert move == M and post.changed == state.changed
        active = SimpleNamespace(step=lambda *_, p=plan: (M, p))
        assert policy.Player(active, mode, W).step(OWN, 0, 0, H) == (
            M,
            strike.State(plan),
        )
    assert policy.Player(fake(ALT), "value", W).step(OWN, 0, 0, H) == (
        ALT,
        strike.State(),
    )


def test_training_guard_and_signed_labels():
    rows = [
        {"key": [group], "x": [1] + [0] * 6, "delta": 1.0}
        for group in assignment_trial.SPLITS["train"]
    ]
    assert report.fit(rows).gain(rows[0]["x"]) > 0
    assert report.fit([dict(t, delta=-1) for t in rows]).gain(rows[0]["x"]) < 0
    with pytest.raises(ValueError):
        report.fit(rows + [dict(rows[0], key=["179"])])
    with pytest.raises(ValueError):
        assignment_case.report([])


def complete(b, m, response=None):
    from junqi._engine import Game

    env = Game(b, 0)
    for e in H:
        assert env.step(tuple(e[1:3])) == e
    line = H + [env.step(m)]
    if response:
        line.append(env.step(response))
    while not env.is_terminal():
        line.append(env.step(env.get_legal_actions()[0]))
    return line, (env.get_rewards()[0] + 1) / 2


def test_report_tracks_reserve_and_rejects_corruption(uniform, monkeypatch):
    b = army(V, 4)
    h, y = complete(b, M)
    line, z = complete(b, ALT, (20, 35))
    g = {
        "group": "163",
        "game": 45,
        "side": 0,
        "first": 0,
        "board": b,
        "events": h,
        "score": y,
    }
    row = {
        "key": ["163", 45, 0, 0],
        "ply": 2,
        "base": y,
        "score": z,
        "suffix": line[2:],
        "kind": "more",
    }
    base = fake(M)

    def audit(r):
        return report.check(g, r, base, None)

    data = audit(row)
    assert data["reply"] == "hit" and data["after"]["spent"] == 4
    assert data["extra"] == [20] and data["after"]["trade"] == -b[20]
    assert (
        not data["after"]["active"]
        and data["before"]["target"] == data["after"]["target"]
    )
    with pytest.raises(ValueError, match="swap"):
        audit(dict(row, kind="less"))
    with pytest.raises(ValueError, match="control"):
        audit(dict(row, key=["163", 45, 1, 0]))
    with pytest.raises(ValueError, match="terminal"):
        audit(dict(row, suffix=line[2:-1]))
    miss = {"key": row["key"], "base": y, "score": y}
    with pytest.raises(ValueError, match="missing"):
        audit(miss)
    monkeypatch.setattr(report.strike_trial, "audit", lambda *_: (2, "more"))
    with pytest.raises(ValueError, match="opportunity"):
        report.check(g, dict(miss, blocked=True), base, None, True)


def test_distinguishes_an_escape_from_a_third_party_hit(monkeypatch):
    own = [0] * 60

    def classify(src, dest, actions, outcome=0):
        monkeypatch.setattr(
            report, "reconstruct", lambda *_: SimpleNamespace(actions=actions)
        )
        return report.reply(
            own, 0, [None, [1, src, dest, outcome, -1, -1], [0, 35, 20]], 0, 35, {20}
        )

    assert classify(20, 35, [], 3) == "hit"
    assert classify(21, 35, [], 3) == "third"
    assert classify(20, 15, [(35, 15)]) == "moved"
    assert classify(20, 15, []) == "escaped"
    assert classify(20, 15, [(35, 15)], 1) == "moved"
    assert classify(20, 15, [], 2) == "destroyed"
    assert classify(20, 15, [(35, 15)], 3) == "destroyed"
    assert classify(20, 15, [], 3) == "destroyed"
    assert classify(21, 25, []) == "cut"
    assert classify(21, 22, [(35, 20)]) == "used"


def test_shelter_requires_both_contact_and_a_reply():
    from scripts import assignment_probe as probe

    b = [0] * 60
    b[36], b[30], b[20] = 10, -13, 3
    assert probe.escapes(b, 36, 30, {4, 9, 10})
    assert not probe.escapes(b, 36, 30, {1, 2, 3, 10})
    b[20], b[35] = 0, 3
    assert not probe.escapes(b, 36, 30, {9})
    assert not probe.escapes(b, 36, 30, {1, 10, 11})
    assert probe.options(V, M)[1]["both"]


def test_visibility_probe_survives_mirroring():
    from scripts import assignment_probe as probe
    from scripts.reexposure_games import orient

    board = army(V, 9)
    line, _ = complete(board, ALT)
    obs = list(probe.scan(board, 0, line, 0))
    assert obs and obs[0][1]["both"]
    assert list(probe.scan(*orient(board, 0, line, 1), 1)) == obs
    with pytest.raises(ValueError, match="truncated"):
        list(probe.scan(board, 0, line[:-1]))


def test_frozen_weights_and_complete_stress_sets(capsys):
    from scripts import assignment_stress as stress

    model = value.Model.load()
    assert model.accept([-1, 0, 1, 0, 0, -0.5, 0])
    assert not model.accept([1, 0, -1, 0, 0, 0.5, 0])
    rows = [
        {"key": key, "world": i, "scores": [1, 0.5]}
        for key in (["179", 111, 0, 0], ["179", 180, 1, 0])
        for i in range(12)
    ]
    stress.report(rows)
    assert capsys.readouterr().out.count("[12, 6.0]") == 2
    with pytest.raises(ValueError):
        stress.report(rows[:11] + rows[12:])
    with pytest.raises(ValueError):
        stress.report(rows[:11] + rows[10:])
