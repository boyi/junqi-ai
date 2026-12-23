"""Last mobile unit, including public ply 97 from seed 108003, game 65."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi._engine import Game, moves
from junqi.agents.inference import probabilities
from junqi.audit_tactics import inspect_deep
from junqi.envs.game import View, reconstruct
from junqi.models.policy import load_actor
from junqi.search.endgame import endgame_prior, mobile, terminal_moves
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED


# Own ranks and public moves only. Both commanders fell on ply 5.
OWN = [0] * 30 + [
    1, 9, 8, 6, 1, 10, 0, 7, 0, 6, 7, 5, 0, 1, 10,
    3, 0, 2, 0, 2, 3, 11, 4, 5, 4, 11, 12, 11, 3, 2,
]
PREFIX = (
    (32, 27, 1), (29, 34, 1), (27, 28, 1), (34, 33, 1), (31, 33, 3), (24, 39, 3),
    (28, 26, 1), (25, 26, 3), (44, 19, 3), (14, 49, 1), (37, 32, 0), (9, 44, 0),
    (32, 31, 0), (44, 48, 0), (30, 8, 2), (48, 42, 0), (35, 20, 3), (49, 48, 0),
    (40, 15, 3), (48, 52, 1), (47, 46, 0), (52, 51, 2), (54, 9, 0), (42, 48, 0),
    (31, 32, 0), (48, 54, 0), (53, 54, 3), (10, 45, 3), (50, 10, 0), (16, 21, 0),
    (32, 27, 0), (12, 11, 0), (27, 22, 1), (11, 10, 1), (22, 17, 0), (7, 11, 0),
    (17, 13, 0), (10, 50, 0), (13, 7, 0), (5, 45, 0), (7, 6, 2), (21, 26, 0),
    (41, 36, 0), (45, 40, 0), (36, 40, 1), (26, 27, 0), (40, 5, 0), (27, 32, 0),
    (5, 10, 0), (32, 36, 0), (10, 15, 0), (36, 42, 0), (15, 5, 0), (42, 48, 0),
    (5, 0, 2), (48, 52, 0), (9, 8, 1), (52, 53, 0), (8, 7, 0), (53, 48, 0),
    (7, 2, 2), (48, 54, 0), (59, 54, 2), (54, 52, 0), (43, 38, 0), (52, 48, 0),
    (38, 32, 0), (48, 53, 0), (32, 6, 1), (11, 6, 1), (46, 42, 0), (53, 52, 0),
    (42, 36, 0), (52, 46, 0), (36, 31, 0), (46, 45, 0), (31, 32, 0), (45, 40, 0),
    (32, 27, 0), (40, 46, 0), (27, 26, 0), (46, 52, 0), (26, 21, 0), (52, 57, 2),
    (21, 17, 0), (50, 46, 0), (17, 11, 0), (46, 52, 0), (11, 5, 0), (52, 53, 0),
    (5, 10, 0), (53, 54, 0), (10, 15, 0), (54, 52, 0), (15, 5, 0), (52, 46, 0),
)


def position(mirror, side):
    def cell(i):
        if mirror:
            i += 4 - 2 * (i % 5)
        return 59 - i if side else i

    events = []
    for k, (i, j, outcome) in enumerate(PREFIX):
        flags = [cell(56), cell(1)] if k == 4 else [-1, -1]
        if side:
            flags.reverse()
        events.append([side ^ (k % 2), cell(i), cell(j), outcome, *flags])
    return reconstruct([OWN[cell(i)] for i in range(60)], side, side, events)


@pytest.mark.parametrize("name", ["TACTIC-009", "TACTIC-010", "TACTIC-012"])
@pytest.mark.parametrize("mirror", [False, True])
def test_keep_the_last_platoon(mirror, name):
    torch.set_num_threads(1)
    v = position(mirror, 0)
    assert position(mirror, 1) == v
    attack = (9, 8) if mirror else (5, 6)
    evidence = Evidence(v.history)
    guard = Guard(v, evidence)
    assert min(guard.known[attack[1]]) == v.board[attack[0]] == 2
    assert inspect_deep(v, attack)["avoidable_last_loss"] == 1
    if not mirror:
        old = probabilities(load_actor(BUNDLED["TACTIC-008"]), v)
        assert v.actions[old.index(max(old))] == attack
    model = load_actor(BUNDLED[name])
    scores = probabilities(model, v)
    assert scores[v.actions.index(attack)] == 0
    assert probabilities(model, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(scores)
    choice = v.actions[scores.index(max(scores))]
    _, bad, risks = terminal_moves(v, guard)
    assert choice not in bad | risks

    rng = Random(109003)
    sampler = Sampler(evidence, [[1.0] * 12] * len(ORIGINS))
    worlds = set()
    for _ in range(8):
        b = opening(v)
        for i, rank in sampler.draw(rng).items():
            b[i] = -rank
        worlds.add(tuple(b))
        sim = Simulation(b, v.history)
        assert sim.decision() == v
        assert probabilities(model, sim.decision()) == pytest.approx(scores)
        sim.move(attack)
        sim.game.step(sim.game.get_legal_actions()[0])
        assert sim.game.result() == (1, "blocked")
        sim = Simulation(b, v.history)
        sim.move(choice)
        for reply in sim.game.get_legal_actions():
            g = Game.position(sim.game.get_global_state()[0], 1)
            g.step(reply)
            assert not g.result() or g.result()[0] != 1
    assert len(worlds) > 1


def puzzle(ours, enemy, quiet=0):
    b = [ours.get(i, -13 if i in enemy else 0) for i in range(60)]
    v = View(tuple(b), (False,) * 60, quiet, tuple(moves(b, 0)))
    for i, ranks in enemy.items():
        b[i] = -min(ranks)
    guard = SimpleNamespace(
        known=enemy, possible=b, allowed=set(v.actions), wins=set(), forced=set(), danger=set()
    )
    return v, guard


def test_mutual_capture_wins_only_if_enemy_is_also_blocked():
    action = (5, 6)
    for spare in ({}, {20: {2}}, {0: {2, 11}}):
        v, guard = puzzle({5: 2, 56: 12, 58: 8}, {1: {12}, 6: {2}, **spare})
        assert mobile(v.board, 0) == 1
        wins, losses, risks = terminal_moves(v, guard)
        assert (action in wins) == (not spare)
        assert (action in losses) == (20 in spare)
        assert (action in risks) == (0 in spare)
        for rank in spare.get(0, {0}):
            b = guard.possible.copy()
            b[0] = -rank
            game = Game.position(b, 0)
            game.step(action)
            if not game.is_terminal():
                game.step(game.get_legal_actions()[0])
            assert game.result() == (int(20 in spare or rank == 2), "blocked")


def test_capture_reply_camp_repetition_mask_and_hq():
    v, guard = puzzle({5: 2, 56: 12}, {1: {12}, 20: {2, 3}})
    wins, losses, risks = terminal_moves(v, guard)
    assert (5, 10) in losses and (5, 11) not in losses | risks
    guard.allowed = {(5, 10), (5, 11)}
    prior = [float(a == (5, 10)) for a in v.actions]
    assert endgame_prior(v, guard, prior, {})[v.actions.index((5, 11))] == 1
    v, guard = puzzle({6: 5, 56: 12}, {1: {2}, 3: {12}, 25: {3}})
    assert (6, 1) in terminal_moves(v, guard)[1]
    v, guard = puzzle({6: 5, 56: 12}, {1: {12}, 3: {2}, 25: {3}})
    assert (6, 1) in terminal_moves(v, guard)[0]


def test_quiet_draw_beats_lost_defence_but_not_immediate_win():
    v, guard = puzzle({50: 2, 56: 12}, {1: {12}, 51: {2}, 25: {3}}, quiet=69)
    guard.danger = {51}
    guard.forced = {(50, 51)}
    prior = [float(a in guard.forced) for a in v.actions]
    assert endgame_prior(replace(v, quiet=68), guard, prior, {}) == prior
    after = endgame_prior(v, guard, prior, {})
    assert sum(after) == pytest.approx(1) and not after[v.actions.index((50, 51))]
    v, guard = puzzle({50: 2, 56: 12}, {1: {12}, 51: {2}}, quiet=69)
    prior = [float(a == (50, 46)) for a in v.actions]
    assert endgame_prior(v, guard, prior, {})[v.actions.index((50, 51))] == 1


def test_engineer_detour_is_only_a_possible_counterattack():
    action = (54, 53)
    v, guard = puzzle({54: 1, 56: 12}, {1: {12}, 28: {1, 2}})
    assert action in terminal_moves(v, guard)[2]
    for rank in (1, 2):
        b = guard.possible.copy()
        b[28] = -rank
        game = Game.position(b, 0)
        game.step(action)
        assert ((28, 53) in game.get_legal_actions()) == (rank == 1)


def test_blocking_last_exit_with_a_camp_wins_before_draw():
    v, guard = puzzle({16: 2, 56: 12}, {1: {12}, 5: {11}, 6: {2}, 7: {11}}, quiet=69)
    action = (16, 11)
    game = Game.position(guard.possible, 0)
    assert moves(guard.possible, 1) == [(6, 11)]
    game.step(action)
    assert game.result() == (0, "blocked")
    assert action in terminal_moves(v, guard)[0]


def test_low_probability_reply_does_not_cancel_a_flag_race():
    # A mine cannot move, a bomb or division can trade with the last division.
    v, guard = puzzle({50: 7, 56: 12}, {0: {7, 10, 11}, 1: {12}, 48: {6}})
    fast, slow = (50, 5), (50, 10)
    prior = [{fast: 0.8, slow: 0.2}.get(a, 0) for a in v.actions]
    assert fast in terminal_moves(v, guard)[2]
    for risk in (0.02, 0.98):
        row = [0.0] * 12
        row[6], row[9], row[10] = risk / 2, risk / 2, 1 - risk
        after = endgame_prior(v, guard, prior, {0: row})
        assert v.actions[after.index(max(after))] == (fast if risk < 0.5 else slow)
        assert after[v.actions.index(fast)] > 0
