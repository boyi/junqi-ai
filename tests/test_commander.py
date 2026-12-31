"""Regression views include our initial half and public moves, never enemy ranks."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.audit_tactics import inspect, inspect_deep
from junqi.envs.game import reconstruct
from junqi.models.commander import encode
from junqi.models.locator import Locator
from junqi.models.policy import load_actor
from junqi.search import bomb_plan, commander, counter, watch
from junqi.search.evidence import Evidence
from junqi.search.tree import Simulation
from scripts import commander_rows
from scripts.commander_audit import window
from scripts.recall_trial import verify
from scripts.sequence_stress import panel

CASES = json.loads(Path(__file__).with_name("commander_views.json").read_text())


@pytest.fixture(scope="module")
def actor():
    path = Path(__file__).parents[1] / "experiments" / "061.pt"
    if not path.exists():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    return load_actor(path)


def case(number, after=False):
    row = CASES[str(number)]
    events = list(row["events"])
    if after:
        events.extend(([0, *row["move"], 0, -1, -1], row["reply"]))
    v = reconstruct([0] * 30 + row["own"], 0, events[0][0], events)
    return v, tuple(row["old"])


@pytest.mark.parametrize("n", [35, 40, 43, 81, 106])
def test_identical_contact_features_across_worlds_and_colours(actor, n):
    v, m = case(n)

    def policy(u, cell):
        pos = encode(actor, u, cell)
        return pos.target, pos.base, pos.rows.tolist()

    y = policy(v, m[1])
    verify(v, m[1], y, policy=policy)
    assert 0 < y[1] < 1 and y[2][y[0]][0] == 1


def test_unmasked_input_is_refused():
    v, m = case(40)
    b = list(v.board)
    b[m[1]] = -9
    leaked = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        encode(None, leaked, m[1])
    with pytest.raises(ValueError, match="unmasked"):
        commander.consider(None, leaked, m, None, ["track"])
    with pytest.raises(ValueError, match="unmasked"):
        watch.decide(None, None, leaked)


def test_same_target_after_it_moves(actor):
    v, m = case(81)
    u, _ = case(81, True)
    origin = Evidence(v.history).at[m[1]]
    assert Evidence(u.history).at[31] == origin and m[1] != 31
    assert watch.repeat(actor, [Locator()], u, (36, 31), -1) is None
    pick = watch.repeat(actor, [Locator()], u, (36, 31), origin)
    assert pick and pick.reason == "defer" and pick.comparison.old_gain < 0


def test_a_cancelled_watch_cannot_override_defence(monkeypatch):
    v, old = case(35)

    def fail(*args):
        pytest.fail("used during a defence")

    monkeypatch.setattr(watch, "repeat", fail)
    monkeypatch.setattr(commander, "consider", fail)
    active = counter.State(1)
    ref = counter.Turn(old, active, "recall")
    monkeypatch.setattr(commander.recall, "decide", lambda *args: (old, ref, None))
    state = watch.State(bomb_plan.State(active, True), 15, 2)
    assert watch.decide(None, None, v, state) == (
        ref,
        old,
        watch.State(state.plan),
        None,
    )


def test_window_follows_original_piece_through_an_empty_square():
    b = [0] * 60
    b[40], b[45], b[50], b[30] = 7, -9, 5, 10
    events = [
        [0, 40, 35, 0],
        [1, 45, 50, 1],
        [0, 35, 50, 2],
        [1, 50, 45, 0],
        [0, 30, 45, 3],
    ]
    c = window(b, events, (40, 45))
    assert c["attacker_lost"] == 1 and c["own_officer"] == 1
    assert c["target_captures"] == 2 and c["later_captures"] == 2
    assert c["target_removed"] == 1 and c["enemy_officer"] == 1


@pytest.mark.parametrize("n", [81, 106])
def test_withdrawal_tracks_the_token_and_expires(actor, monkeypatch, n):
    v, old = case(n)
    u, _ = case(n, True)
    origin = Evidence(v.history).at[old[1]]
    k = encode(actor, v, old[1]).target

    def fixed(_nets, rows):
        # Hold the risk fixed without loading any experimental weights.
        mass = rows[:, :, 0].clone()
        mass[:, k] = 0
        mass *= 0.4 / mass.sum(1, keepdim=True)
        mass[:, k] = 0.6
        return mass

    monkeypatch.setattr(commander, "predict", fixed)
    monkeypatch.setattr(watch, "predict", fixed)

    def policy(position, state):
        return watch.decide(actor, None, position, state)

    first = policy(v, watch.EMPTY)
    ref, m, state, pick = first
    assert ref.move == old and m == tuple(CASES[str(n)]["move"])
    assert pick.reason == "withdraw" and state.plan.used
    assert state.token == origin and state.turns == 2
    verify(v, watch.EMPTY, first, policy=policy)
    second = policy(u, state)
    ref, m, nxt, pick = second
    assert Evidence(u.history).at[ref.move[1]] == origin
    assert pick.reason == "defer" and not u.board[m[1]] and m != ref.move
    assert nxt == state._replace(turns=1)
    verify(u, state, second, policy=policy)
    expired = watch.State(nxt.plan)
    assert policy(u, nxt)[2] == expired
    assert policy(u, expired) == (ref, ref.move, expired, None)


def test_labels_change_without_changing_the_features(actor, monkeypatch):
    v, old = case(81)
    monkeypatch.setattr(commander_rows.agent, "actor", actor, raising=False)
    observed = []
    for rank, board in panel(v, old[1], [8, 9], Random(100), set(), 1):
        sim = Simulation(board, v.history)
        sim.move(old)
        events = CASES["81"]["events"] + list(sim.prefix)
        flipped = [
            (
                1 - p,
                59 - i,
                59 - j,
                kind,
                59 - y if y >= 0 else -1,
                59 - x if x >= 0 else -1,
            )
            for p, i, j, kind, x, y in events
        ]
        row = {
            "pair": [
                {"initial": board, "events": events},
                {"initial": [-x for x in board[::-1]], "events": flipped},
            ]
        }
        rows = commander_rows.contacts((0, row))
        pair = [r for r in rows if r[0][3] == len(v.history)]
        assert len(pair) == 2
        for side, (key, prob, features) in enumerate(pair):
            assert key[1:3] == [side, side] and key[8] == rank
            assert (key[7] == key[9]) == (rank == 9)
            observed.append((prob, features.tolist()))
    assert all(row == observed[0] for row in observed)


def test_cornered_second_officer_has_no_covered_wait(actor):
    v, old = case(35)
    u, _ = case(35, True)
    token = Evidence(v.history).at[old[1]]
    attack = (59, 54)  # L5 to K5
    assert Evidence(u.history).at[54] == token
    assert u.board[59] == 7 and [a for a in u.actions if a[0] == 59] == [attack]
    g = watch.Defence(u).guard
    safe = watch.choices(u, guard=g) - g.hangs - g.losses - g.waste
    quiet = [m for m in safe if not u.board[m[1]]]
    assert quiet and not any(
        watch.covered(u, attack, m, g.known) and watch.recall.invader(u, m) is None
        for m in quiet
    )
    assert watch.repeat(actor, [Locator()], u, attack, token) is None


def test_only_defence_may_concede_a_piece_to_clear_a_square(actor):
    v, m = case(175)
    guard = watch.Defence(v)
    others = [a for a in v.actions if a != m]
    assert m == (52, 47) and len(others) == 34
    assert guard.check([m], 2, True) == {m}
    assert guard.check(others, 2, False) == set(others)
    report = inspect_deep(v, m)
    assert report["losing_attack"] == report["sacrifice_only_defence"] == 1
    verify(v, m, report, policy=inspect_deep)
    assert watch.decide(actor, [Locator()], v)[1] == m


def test_camp_exit_has_four_exposed_alternatives():
    v, m = case(7)
    guard = watch.Defence(v).guard
    assert inspect(v, m)["five_shuttle_moves"] == 1
    assert guard.hangs == set(v.actions) - {m} and len(guard.hangs) == 4
    assert watch.choices(v, guard=guard) == {m}


def test_a_safe_wait_need_not_move_the_attacking_officer(actor):
    v, old = case(142)
    defence = watch.Defence(v)
    waits = [m for m in v.actions if m[0] == old[0] and not v.board[m[1]]]
    assert len(waits) == 5 and not defence.check(waits, 3, True)
    token = Evidence(v.history).at[old[1]]
    result = watch.repeat(actor, [Locator()], v, old, token)
    assert result and result.move == (36, 30)
    assert defence.check([result.move], 3, True)


def test_other_safe_choices_do_not_prove_a_necessary_sacrifice():
    path = Path(__file__).with_name("safety_cases.json")
    row = json.loads(path.read_text())["losing_attack"]
    events = row["events"]
    v = reconstruct([0] * 30 + row["own"], 0, events[0][0], events)
    report = inspect_deep(v, tuple(row["old"]))
    assert report["losing_attack"] == report["sacrifice_alternative_holds"] == 1
    assert not report["sacrifice_only_defence"]
