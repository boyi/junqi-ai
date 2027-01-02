import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import private_setup
from junqi.models import clock207, race207
from junqi.models.flag_signal import draws
from junqi.search import race207 as policy
from scripts import duel207, field207, race_data207
from scripts.branch_audit import unchanged

CASES = {
    len(q["events"]) + 1: q
    for q in json.loads(Path(__file__).with_name("positions207.json").read_text())
}
CHANGES = {45: (46, 50), 58: (59, 54), 83: (42, 48), 99: None, 141: None}


def view(ply):
    r = CASES[ply]
    return policy.reconstruct([0] * 30 + r["own"], 0, r["start"], r["events"]), tuple(
        r["old"]
    )


@pytest.mark.parametrize("ply", CASES)
def test_private_features_without_enemy_and_after_reflection(ply):
    r = CASES[ply]
    v, m = view(ply)
    q = race207.Position(v)
    z = q.row(m)
    assert len(z) == clock207.WIDTH
    u = policy.mirror(v)
    flipped = race207.Position(u)
    for a in v.actions:
        if not v.board[a[1]]:
            assert q.row(a) == flipped.row(policy.action(a))
    boards = list(draws(v, 4, 207))
    assert len(set(map(tuple, boards))) > 1
    for b in boards:
        for args in unchanged(v, b, r["start"], r["events"]):
            assert race207.Position(policy.reconstruct(*args)).row(m) == z


@pytest.mark.parametrize(
    "options,expected", [({1, 2, 10}, 0), ({2, 11}, 0), ({2, 7, 11}, 1), ({9}, 1)]
)
def test_mobile_high_rank_requires_an_actual_candidate(options, expected):
    b = [0] * 60
    b[20] = -min(options)
    moves = [(20, 21), (20, 25)]
    row = race207.forces(b, {20: frozenset(options)}, 1, {56}, moves, moves)
    assert row[18] == expected


def test_unmasked_enemy_and_invalid_proposals_are_rejected():
    v, m = view(45)
    b = list(v.board)
    b[b.index(-13)] = -3
    leaked = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        race207.Position(leaked)
    with pytest.raises(ValueError, match="unmasked"):
        policy.choose(leaked, m, [])
    with pytest.raises(ValueError):
        policy.eligible(v, (0, 0))
    hit = next(t for t in v.actions if v.board[t[1]] < 0)
    assert policy.choose(v, hit, []) is None
    for a in (hit, (0, 0)):
        with pytest.raises(ValueError):
            race207.Position(v).row(a)
    with pytest.raises(ValueError):
        race207.Position(replace(v, quiet=69)).row(m)
    assert policy.choose(replace(v, quiet=50), m, []) is None


@pytest.mark.parametrize(
    "score,kind,wdl,soon",
    [
        (1, "flag", 2, 4),
        (1, "blocked", 2, 3),
        (0, "flag", 0, 0),
        (0, "blocked", 0, 1),
        (0.5, "quiet", 1, 2),
    ],
)
def test_two_clocks(score, kind, wdl, soon):
    for k in (0, 1, 12):
        assert race_data207.targets(score, kind, k) == (wdl, soon)
    assert race_data207.targets(score, kind, 13) == (wdl, 2)
    with pytest.raises(ValueError):
        race_data207.targets(score, kind, -1)
    with pytest.raises(ValueError):
        race_data207.targets(1, "quiet", 1)


def test_paired_labels_under_physical_swap():
    from junqi._engine import Game

    from scripts.fresh198 import games

    r = CASES[45]
    v, m = view(45)
    a = next(draws(v, 1, 281))
    g = Game(a, r["start"])
    h = list(r["events"])
    for e in h:
        assert g.step(tuple(e[1:3])) == e
    h.append(g.step(m))
    while not g.is_terminal():
        s = g.current_player()
        u = policy.reconstruct(private_setup(a, s), s, r["start"], h)
        h.append(g.step(policy.rotate(u.actions[0], s)))
    left = race_data207.rows((1, a, r["start"], h))
    assert left and left == race_data207.rows((1, *games.orient(a, r["start"], h, 1)))
    assert any(z[1] == 44 and z[4:] == race207.Position(v).row(m) for z in left)
    with pytest.raises(ValueError):
        race_data207.rows((1, a, r["start"], h[:45]))


def test_rank_must_improve_terminal_and_near_term_without_a_dissent(monkeypatch):
    # The other three networks prefer all four moves. The last network
    # rejects move 2. Move 3 has no short-term change. Move 4 exposes us.
    values = torch.tensor(
        [[0.4, 0.5, 0.6, 0.7, 0.75]] * 3 + [[0.4, 0.5, 0.38, 0.7, 0.75]]
    )
    p = torch.stack([1 - values, values * 0, values], dim=2)
    q = torch.tensor(
        [
            [
                [0.1, 0, 0.8, 0, 0.1],
                [0.1, 0, 0.7, 0, 0.2],
                [0.1, 0, 0.7, 0, 0.2],
                [0.1, 0, 0.8, 0, 0.1],
                [0.2, 0, 0.3, 0, 0.5],
            ]
        ]
        * 4
    )
    monkeypatch.setattr(policy, "predict", lambda *_: (p, q))
    moves = [(2, i) for i in range(4)]
    assert [r.move for r in policy.ranked(None, None, moves)] == moves[:1]
    assert [r.move for r in policy.ranked(None, None, moves, auxiliary=False)] == [
        moves[3],
        moves[2],
        moves[0],
    ]


class Reference:
    def __init__(self, post):
        self.post = post

    def step(self, own, seat, f, h, pending):
        return policy.rotate(CASES[45]["old"], seat), self.post


def test_one_change_with_remaining_defence_and_original_plan_veto(monkeypatch):
    v, m = view(45)
    r = CASES[45]
    target = CHANGES[45]

    def offer(models, x, options, **kwargs):
        return [
            policy.Proposal(
                options[options.index(policy.action(target))], 0.2, 0.2, 0, 0.1
            )
        ]

    monkeypatch.setattr(policy, "ranked", offer)
    pending = policy.State(base=object())
    state = policy.State(warned=True)
    b = next(draws(v, 1, 45))
    for args in unchanged(v, b, r["start"], r["events"]):
        seat = args[1]
        for pre, post in ((pending, state), (state, pending)):
            p = policy.Player(Reference(post), None)
            assert p.step(*args, pre) == (policy.rotate(m, seat), post)
            assert p.change is None
        p = policy.Player(Reference(state), None)
        a, future = p.step(*args)
        assert policy.rotate(a, seat) == target
        assert future == policy.mine_guard.Pending(state, v, target, 2)
        assert p.step(*args) == (policy.rotate(m, seat), state)


def test_rejected_under_incomplete_proof_or_possible_immediate_win(monkeypatch):
    v, m = view(45)
    monkeypatch.setattr(
        policy,
        "ranked",
        lambda *_a, **_k: [
            policy.Proposal(policy.action(CHANGES[45]), 0.2, 0.2, 0, 0.1)
        ],
    )
    assert policy.choose(v, m, None).move == CHANGES[45]
    assert policy.choose(v, m, None, budget=1) is None
    monkeypatch.setattr(
        policy.blockade,
        "analyze",
        lambda *_: policy.blockade.Outlook(True, False, False),
    )
    assert policy.choose(v, m, None) is None


def test_separate_starts_and_grouped_scoring(tmp_path):
    jobs = field207.schedule()
    assert len(jobs) == 144
    assert all(
        n == j and b == c and f == 0 and g == 1
        for (n, b, f), (j, c, g) in zip(jobs[::2], jobs[1::2], strict=True)
    )
    path = tmp_path / "incomplete"
    path.write_text(json.dumps({"key": [1, 0, 0], "base": 1, "score": 1}) + "\n")
    with pytest.raises(ValueError, match="missing paired"):
        duel207.report([((1, 0, 0), None, 0, [], 1)], path)


@pytest.mark.parametrize("ply", CASES)
def test_frozen_ensemble_and_rotations(ply):
    if not os.environ.get("JUNQI_MODELS_207"):
        pytest.skip("set JUNQI_MODELS_207 to the fit207 output directory")
    r = CASES[ply]
    v, m = view(ply)
    nets = duel207.load(Path(os.environ["JUNQI_MODELS_207"]) / "joint.pt")
    choice = policy.choose(v, m, nets)
    assert (choice.move if choice else None) == CHANGES[ply]
    if choice:
        b = next(draws(v, 1, 721))
        duel207.confirm(v, m, choice, b, r["start"], r["events"], nets, True)
        assert policy.mine_guard.holds(policy.Defence(v), choice.move, 3, 24000)


@pytest.mark.parametrize("ply,expected", [(45, True), (58, False), (83, False)])
def test_engineer_access_is_measured_after_the_move(ply, expected):
    v, old = view(ply)
    m = CHANGES[ply]
    assert policy.at_gate(v, m) is expected
    assert policy.at_gate(policy.mirror(v), policy.action(m)) is expected
    if ply in (45, 58):
        assert v.board[m[0]] == 1 and v.board.index(-12) == (1 if ply == 45 else 3)
        assert not policy.at_gate(v, old)


@pytest.mark.parametrize("ply", CASES)
def test_gate_is_a_veto_only_even_after_rotating(ply):
    if not os.environ.get("JUNQI_MODELS_207"):
        pytest.skip("set JUNQI_MODELS_207 to the fit207 output directory")
    v, old = view(ply)
    nets = duel207.load(Path(os.environ["JUNQI_MODELS_207"]) / "joint.pt")
    before = policy.choose(v, old, nets)
    assert policy.proposal(v, old, nets) == before
    gate = policy.proposal(v, old, nets, gate=True)
    if ply == 45:
        assert gate is not None and gate == before
        r = CASES[ply]
        b = next(draws(v, 1, 723))
        duel207.confirm(v, old, gate, b, r["start"], r["events"], nets, True, gate=True)
    else:
        assert gate is None


def expiry(index, offset):
    obj = json.loads(Path(__file__).with_name("expire207.json").read_text())[index]
    v = policy.reconstruct(
        [0] * 30 + obj["own"], 0, obj["first"], obj["prefix"] + obj["tail"][:offset]
    )
    return v, tuple(obj["tail"][offset][1:3])


@pytest.mark.parametrize("index", [0, 1])
def test_fourth_reply_diagnostic(index, monkeypatch):
    from junqi.search.renew207 import renew

    origin, change = expiry(index, 0)
    v, m = expiry(index, 2)
    state = policy.State()
    before = policy.mine_guard.Pending(state, origin, change, 2)
    after = policy.mine_guard.Pending(state, v, m, 1)
    assert renew(None, v, m, before, after, budget=1) is after
    assert renew(None, v, m, before, replace(after, token=5)).token == 5
    assert (
        renew(
            None, v, m, before, replace(after, base=policy.State(base=object()))
        ).depth
        == 1
    )
    with pytest.raises(ValueError, match="history"):
        renew(None, v, m, replace(before, move=(1, 2)), after)
    decision = renew(None, v, m, before, after)
    if index == 0:
        assert decision == replace(after, depth=2)
        u, old = expiry(0, 4)
        d = policy.Defence(u)
        assert policy.mine_guard.holds(d, old, 1)
        assert not policy.mine_guard.holds(d, old, 2, 24000)
        assert (
            len([a for a in u.actions if policy.mine_guard.holds(d, a, 2, 24000)]) == 9
        )
    else:
        assert decision is after
        d = policy.Defence(v)
        safe = {a for a in v.actions if policy.mine_guard.holds(d, a, 3, 24000)}
        assert len(safe) == 4 and safe <= d.guard.hangs
        monkeypatch.setattr(
            policy.mine_guard, "choose", lambda actor, v, pool: min(pool)
        )
        offer = renew(None, v, m, before, after, sacrifice=True)
        assert offer.depth == 2 and offer.move in safe


def test_untrained_or_incomplete_network_is_not_scored(tmp_path):
    nets = [clock207.Network()]
    with pytest.raises(ValueError):
        clock207.predict(nets, [[0] * clock207.WIDTH])
    path = tmp_path / "short.pt"
    torch.save([nets[0].state_dict()], path)
    with pytest.raises(ValueError):
        clock207.read(path)
