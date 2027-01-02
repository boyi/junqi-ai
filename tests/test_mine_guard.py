"""Conditional danger at a mined flag entrance and the response after clearance."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from junqi._engine import Game

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140
from junqi.search import mine_guard as mg
from junqi.search.route_attack import Proof
from junqi.search.sampling import opening
from scripts import mine_guard_audit as audit
from scripts import mine_guard_renew, mine_guard_trial, rail_check, route_variants
from scripts.branch_audit import unchanged

CASES = list(audit.fixtures())
_, V, OLD = CASES[2]
H = route_variants.public(V)
START = opening(V)
MOVE = (41, 46)


@pytest.mark.parametrize(
    "index,new,counts",
    [
        (0, (55, 50), (9, 34, 66, 4022)),
        (1, (33, 30), (8, 33, 64, 5330)),
        (2, MOVE, (9, 10, 44, 1737)),
        # Both interventions hold locally. Only the second won the full match.
        (6, (26, 29), (9, 16, 21, 865)),
        (7, (46, 40), (8, 35, 40, 1071)),
    ],
)
def test_all_legal_replies_both_seats_and_every_supported_arriving_rank(
    index, new, counts
):
    _, v, old = CASES[index]
    r = audit.verify(v, old, new)
    assert tuple(r[k] for k in ("ranks", "lines", "first", "second")) == counts
    assert audit.defend(audit.ck.position(v), old, 3) is None


def test_only_a_complete_plan_can_change_a_quiet_move(monkeypatch):
    d = mg.alarm(V, OLD)
    assert d and mg.options(V, OLD) == [MOVE]
    assert not mg.holds(d, MOVE, 3, 1)
    assert not mg.holds(d, OLD, 2, 1000000)
    assert mg.options(replace(V, quiet=66), OLD) == []
    assert not mg.alarm(V, MOVE)
    assert mine_guard_trial.screen(START, 0, H + [[0, *OLD, 0, -1, -1]])
    with pytest.raises(ValueError, match="illegal"):
        mg.options(V, (0, 0))
    b = list(V.board)
    b[26] = -1
    with pytest.raises(ValueError, match="unmasked"):
        mg.options(replace(V, board=tuple(b)), OLD)
    monkeypatch.setattr(mg, "coverage_status", lambda *args: None)
    assert mg.options(V, OLD) == []
    monkeypatch.setattr(mg, "extended_defence", lambda *args: False)
    assert not mg.alarm(V, OLD)


def fake(step, monkeypatch):
    def prior(actor, v):
        return [1.0 / len(v.actions)] * len(v.actions)

    monkeypatch.setattr(mg, "neural_prior", prior)
    monkeypatch.setattr(mg.intercept, "neural_prior", prior)
    return mg.Player(SimpleNamespace(base=SimpleNamespace(actor=None), step=step))


def test_counter_uses_the_same_plan_after_an_engineer_takes_the_mine(monkeypatch):
    army = rail_check.sample(V, 26)
    game = Game(army, 0)
    h = H.copy()
    for e in H:
        assert game.step(tuple(e[1:3])) == e

    start = advance140.State(warned=True)

    def step(own, side, first, history, pending):
        assert pending == start
        delta = len(history) - len(H)
        if delta == 0:
            return rotate(OLD, side), start
        v = reconstruct(own, side, first, history)
        if delta == 2:
            # An unsafe follow-up must be replaced and its tentative state dropped.
            bad = next(m for m in v.actions if m[1] != 51)
            return rotate(bad, side), advance140.State(base=object())
        assert delta == 4
        return rotate(v.actions[0], side), start

    player = fake(step, monkeypatch)
    player.recheck = True
    states = [start, start]
    for response, expected in [((26, 51), MOVE), ((0, 5), (46, 51)), (None, None)]:
        view = reconstruct(START, 0, 0, h)
        actions = []
        for side, args in enumerate(unchanged(view, army, 0, h)):
            action, states[side] = player.step(*args, states[side])
            actions.append(rotate(action, side))
        assert states[0] == states[1] and actions[0] == actions[1]
        if response is None:
            assert not isinstance(states[0], mg.Pending)
            assert mg.holds(mg.Defence(view), actions[0], 1, 1000000)
            break
        assert actions[0] == expected and states[0].base == start
        with pytest.raises(ValueError, match="different defence"):
            player.step(START, 0, 0, h, states[0])
        for action in (expected, response):
            h.append(game.step(action))


def test_preserve_existing_ownership_and_fast_wins(monkeypatch):
    for state, post in [
        (advance140.State(base=object()), advance140.State()),
        (None, advance140.State(base=object())),
        (None, Proof(V, 3, {(): OLD})),
    ]:
        player = fake(lambda *args, post=post: (OLD, post), monkeypatch)
        assert player.step(START, 0, 0, H, state) == (OLD, post)


@pytest.mark.parametrize("index,already,now", [(3, True, True), (4, False, False)])
def test_dont_infer_intent_from_access_not_created_by_the_opponent(index, already, now):
    _, v, old = CASES[index]
    _, x, y, _, captured, *_ = v.history[-1]
    gate = v.board.index(12) - 5
    before = list(v.board)
    before[x], before[y] = -13, captured
    assert mg.rail_alarm.reaches(before, x, gate) == already
    assert mg.rail_alarm.reaches(v.board, y, gate) == now
    assert mg.options(v, old, all_arrivals=True)
    assert not mg.options(v, old)


def test_a_camp_exit_cannot_be_detected_from_reverse_legal_moves():
    _, v, old = CASES[5]
    camp = v.history[-1][2]
    gate = v.board.index(12) - 5
    b = list(v.board)
    b[old[1]], b[old[0]] = b[old[0]], 0
    b[gate] = 1
    assert (gate, camp) not in audit.moves(b, 0)
    assert mg.newly_open(v)
    result = audit.verify(v, old, (43, 48))
    assert result["lines"] == 36 and result["path"] == (camp, gate)


def test_recheck_the_original_engineer_after_two_unrelated_enemy_moves(monkeypatch):
    _, start, old = CASES[1]
    prefix = route_variants.public(start)
    first = prefix[0][0]
    own = opening(start)
    token = mg.Evidence(start.history).at[28]
    history = prefix + [
        [0, 33, 30, 0, -1, -1],
        [1, 48, 49, 2, -1, -1],
        [0, 11, 6, 2, -1, -1],
        [1, 13, 19, 0, -1, -1],
    ]
    v = reconstruct(own, 0, first, history)
    action = (30, 10)
    assert not mg.options(v, action)
    choices = mg.release(v, action, token)
    assert choices and action not in choices
    assert not mg.release(v, action, mg.Evidence(start.history).at[48])
    assert audit.defend(audit.ck.position(v), action, 2) is None

    def step(own, side, first, h, pending):
        proposal = {0: old, 2: (11, 6), 4: action}[len(h) - len(prefix)]
        return rotate(proposal, side), advance140.State()

    player = fake(step, monkeypatch)
    player.recheck = True
    choose = mg.choose
    monkeypatch.setattr(
        mg,
        "choose",
        lambda actor, q, pool: (33, 30) if q == start else choose(actor, q, pool),
    )
    army = rail_check.sample(v, 28)
    control = {"events": prefix, "board": army, "first": first}
    suffix = history[-4:] + [[0, *action, 0, -1, -1]]
    row = {"ply": len(prefix), "suffix": suffix, "entries": 1}
    assert mine_guard_renew.possible(control, row)
    assert not mine_guard_renew.possible(control, dict(row, suffix=suffix[:4]))
    for side, args in enumerate(unchanged(v, army, first, history)):
        b, seat, f, h = args
        pending = None
        for offset in (0, 2):
            end = len(prefix) + offset
            m, pending = player.step(b, seat, f, h[:end], pending)
            assert rotate(m, side) == tuple(history[end][1:3])
            assert pending.token == token
        m, extension = player.step(*args, pending)
        defence = rotate(m, side)
        assert defence in choices
        assert extension.token == token and extension.depth == 1
        assert audit.defend(audit.ck.position(v), defence, 2) is not None
        fixed, done = player.step(*args, replace(pending, token=None))
        assert rotate(fixed, side) == action and not isinstance(done, mg.Pending)
