"""Regression for the isolated runner in seed 281006 game 105, before ply 85."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi._engine import raids
from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, BOARD, RULES, reconstruct
from junqi.models.policy import load_actor
from junqi.search.containment import can_reply, mobility_bounds, reconsider, screened, space
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.joint import LAYOUTS, restrict
from junqi.search.sampling import Sampler, match, opening
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED
from scripts import compare_moves
from scripts.verify_containment import divergence

# No enemy setup, future moves or terminal label.
OWN = [0] * 30 + [
    5, 1, 9, 1, 4, 10, 0, 7, 0, 10, 2, 2, 0, 3, 4,
    1, 0, 3, 0, 7, 8, 11, 6, 6, 5, 11, 12, 11, 2, 3,
]
EVENTS = (
    (32, 27, 1), (22, 27, 3), (37, 32, 0), (15, 21, 0), (30, 25, 1), (21, 25, 1),
    (35, 25, 3), (20, 40, 3), (45, 25, 0), (18, 23, 0), (50, 30, 0), (10, 25, 1),
    (30, 25, 1), (5, 25, 2), (25, 26, 1), (23, 27, 0), (26, 27, 3), (28, 51, 1),
    (52, 51, 1), (19, 23, 0), (32, 27, 0), (23, 27, 3), (34, 29, 1), (24, 29, 1),
    (39, 29, 3), (14, 39, 0), (31, 14, 0), (9, 14, 1), (44, 39, 1), (14, 29, 0),
    (33, 10, 0), (29, 25, 0), (10, 11, 0), (25, 45, 0), (47, 46, 0), (45, 50, 0),
    (51, 50, 1), (12, 17, 0), (50, 10, 0), (16, 21, 0), (39, 9, 0), (21, 26, 0),
    (49, 14, 0), (26, 28, 0), (54, 19, 0), (28, 27, 0), (19, 13, 0), (27, 25, 0),
    (13, 7, 2), (25, 50, 0), (14, 13, 0), (50, 51, 0), (53, 51, 1), (17, 21, 0),
    (10, 5, 0), (21, 27, 0), (5, 6, 1), (7, 6, 3), (11, 7, 0), (27, 7, 3),
    (13, 17, 0), (0, 5, 0), (9, 13, 0), (5, 35, 0), (17, 11, 0), (35, 36, 0),
    (11, 12, 0), (36, 42, 0), (12, 7, 0), (42, 37, 0), (7, 11, 0), (37, 36, 0),
    (11, 17, 0), (36, 35, 0), (17, 23, 0), (35, 45, 0), (23, 19, 0), (45, 30, 0),
    (19, 14, 0), (30, 31, 0), (13, 9, 0), (31, 36, 0), (14, 13, 0), (36, 32, 0),
)


def position(side=0, mirror=False):
    def square(i):
        if mirror:
            i += 4 - 2 * (i % 5)
        return 59 - i if side else i

    history = []
    for ply, (x, y, outcome) in enumerate(EVENTS):
        flags = [square(56) if ply == 1 else -1, square(3) if ply == 6 else -1]
        if side:
            flags.reverse()
        history.append([side ^ (ply % 2), square(x), square(y), outcome, *flags])
    return reconstruct([OWN[square(i)] for i in range(60)], side, side, history)


@pytest.mark.parametrize("mirror", [False, True])
def test_joint_bounds_include_dead_and_hq_tokens(mirror):
    v = position(mirror=mirror)
    assert v == position(1, mirror)
    assert mobility_bounds(Evidence(())) == (20, 21)
    e = Evidence(v.history)
    assert mobile(Guard(v, e).possible, 1) == 4
    assert mobility_bounds(e) == (1, 2)
    # Independent enumeration with no memoization or local feasibility filter.
    counts = set()
    for layout in LAYOUTS:
        try:
            ranks = match(restrict(e.options, layout), ORIGINS)
        except ValueError:
            continue
        counts.add(sum(cell not in BASES and ranks[t] <= 10 for cell, t in e.at.items()))
    assert counts == {1, 2}
    # A troop entering either headquarters is permanently immobilized.
    e.at[56] = e.at.pop(32)
    assert mobility_bounds(e) == (0, 1)
    e.options[1] = e.options[3] = {11}
    with pytest.raises(ValueError, match="no compatible"):
        mobility_bounds(e)


def test_containment_intercepts_from_identical_public_histories(tmp_path):
    torch.set_num_threads(1)
    v = position()
    assert v.quiet == 24 and mobile(v.board, 0) == 7
    path = tmp_path / "contain.pt"
    base = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    torch.save(base | dict(coverage=True, intercept=True, contain=True), path)
    model = load_actor(path)
    assert model.search.contain
    p = probabilities(model, v)
    assert sum(p) == pytest.approx(1)
    assert v.actions[p.index(max(p))] == (41, 36)
    assert probabilities(model, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(p)
    e = Evidence(v.history)
    sampler = Sampler(e, model.search.distribution(e, v.history).tolist())
    layouts = set()
    for seed in range(12):
        start = opening(v)
        for t, r in sampler.draw(Random(seed)).items():
            start[t] = -r
        layouts.add(tuple(start))
        sim = Simulation(start, v.history)
        assert sim.decision() == v
        assert probabilities(model, sim.decision()) == p
    assert len(layouts) > 1
    model.search.contain = False
    for quiet in (23, 68, 69):
        obs = replace(v, quiet=quiet)
        normal = probabilities(model, obs)
        model.search.contain = True
        assert probabilities(model, obs) == normal
        model.search.contain = False
    if "TACTIC-014" in BUNDLED:
        model = load_actor(BUNDLED["TACTIC-014"])
        normal = probabilities(model, v)
        assert v.actions[normal.index(max(normal))] == (13, 7)
        model.search.contain = True
        assert probabilities(model, v) == p
    if "TACTIC-016" in BUNDLED:
        model = load_actor(BUNDLED["TACTIC-016"])
        assert model.search.contain and model.search.raid and model.search.use_trace
        assert probabilities(model, v) == p


def test_preserve_fights_forced_defence_and_flag_safety():
    v = position()
    e = Evidence(v.history)
    guard = Guard(v, e)
    prior = [float(a == (13, 17)) for a in v.actions]
    assert sum(prior) == 1

    def pick(weights, risks=None):
        return reconsider(v, weights, e, guard, {32: [1] * 12}, risks or {})

    assert pick(prior, dict.fromkeys(v.actions, 1.0)) is prior
    guard.danger = {51}
    assert pick(prior) is prior
    guard.danger.clear()
    guard.forced = {(13, 17)}
    assert pick(prior) is prior
    guard.forced.clear()
    attack = [float(v.board[j] < 0) for _, j in v.actions]
    assert any(attack) and pick(attack) is attack
    e.steps[e.at[2]] = 1
    assert pick(prior) is prior


def test_preserve_possible_blockade():
    board = [0] * 60
    board[30], board[3], board[8] = 9, -12, -13
    v = SimpleNamespace(board=board)
    g = SimpleNamespace(known={3: {12}, 8: {1, 11}})
    assert not can_reply(v, g, (30, 31))
    g.known[8] = {1, 2}
    assert can_reply(v, g, (30, 31))


def test_two_continuation_policies_face_identical_hidden_armies(monkeypatch):
    observed = []
    v = position()
    model = load_actor(BUNDLED["TACTIC-012"])

    def record(board, obs, move, actors):
        assert Simulation(board, obs.history).decision() == v
        observed.append((tuple(board), move, actors))
        return int(actors[0] == "new")

    monkeypatch.setattr(compare_moves, "finish", record)
    actions = ((13, 7), (41, 36))
    result = compare_moves.compare(
        v, actions, model.search, ("old", "opponent"), 3, 123, second_ours="new"
    )
    assert result["separate_policies"] and result["second_better"] == 3
    for first, second in zip(observed[::2], observed[1::2], strict=True):
        assert first[0] == second[0]
        assert first[1:] == (actions[0], ("old", "opponent"))
        assert second[1:] == (actions[1], ("new", "opponent"))


def test_divergence_replays_the_same_mask_when_candidate_is_in_second_game():
    torch.set_num_threads(1)
    original = load_actor(BUNDLED["TACTIC-012"])
    candidate = load_actor(BUNDLED["TACTIC-012"])
    candidate.search.contain = True
    v = position()
    e = Evidence(v.history)
    b = opening(v)
    for token, rank in match(e.options, ORIGINS).items():
        b[token] = -rank
    events = [[s, i, j, result, red, black] for s, i, j, result, _, red, black in v.history]
    fields = dict(initial=b, first=0, rules=RULES, board=BOARD)
    a = dict(fields, players=["a", "b"], game=1, events=events + [[0, 41, 36, 0, -1, -1]])
    old = dict(fields, players=["b", "a"], game=2, events=events + [[0, 13, 17, 0, -1, -1]])
    change = divergence(old, a, candidate, original)
    assert change["game"] == 1 and change["ply"] == 85 and change["upper"] == 2
    with pytest.raises(ValueError, match="policy mismatch"):
        divergence(old, a, original, candidate)


def test_escape_map_distinguishes_trades_camps_and_engineer_turns():
    board = [0] * 60
    board[30], board[56], board[1] = -2, 12, -12
    # A vacant camp is immune to recapture. Occupying it closes that refuge.
    free = space(board, 30, {2: 1})
    board[36] = 9
    assert space(board, 30, {2: 1}) < free
    assert space(board, 30, {8: 1}) == space(board, 30, {9: 1})
    board[36] = 0
    assert space(board, 30, {1: 1}) > free
    board[31] = 2
    assert space(board, 30, {2: 1}) < space(board, 30, {3: 1})


def test_chase_cannot_rely_on_breaking_a_possible_mine():
    # Training seed 1603, opening seed 332002, game 3, before ply 128.
    # Only the friendly setup and public events up to the decision.
    own = [0] * 30 + [
        2, 8, 9, 2, 3, 3, 0, 10, 0, 1, 10, 6, 0, 7, 2,
        3, 0, 1, 0, 1, 5, 7, 4, 11, 4, 6, 5, 11, 12, 11,
    ]
    events = (
        (29, 34, 1), (32, 27, 1), (34, 33, 1), (27, 28, 1), (33, 31, 1), (28, 26, 1),
        (31, 30, 1), (26, 25, 1), (30, 25, 3), (43, 38, 0), (20, 35, 1), (40, 35, 3),
        (15, 45, 1), (50, 45, 2), (24, 39, 3), (47, 42, 0), (22, 27, 0), (41, 36, 0),
        (27, 32, 0), (37, 32, 3), (19, 44, 1), (38, 44, 1), (14, 44, 3), (49, 9, 2),
        (9, 54, 2), (54, 14, 0), (45, 46, 0), (14, 13, 0), (10, 50, 0), (51, 50, 1),
        (5, 53, 1), (52, 53, 1), (46, 52, 0), (50, 52, 1), (18, 23, 0), (13, 9, 0),
        (16, 17, 0), (9, 8, 2), (23, 28, 0), (52, 48, 0), (17, 23, 0), (48, 44, 0),
        (23, 27, 0), (44, 9, 0), (12, 13, 0), (9, 14, 0), (27, 32, 0), (36, 32, 1),
        (28, 26, 0), (32, 27, 0), (26, 27, 3), (14, 9, 0), (0, 5, 0), (9, 19, 0),
        (5, 50, 0), (55, 50, 1), (6, 11, 0), (50, 10, 0), (11, 10, 2), (10, 5, 0),
        (7, 11, 0), (5, 7, 0), (11, 17, 0), (19, 14, 0), (17, 23, 0), (7, 6, 0),
        (23, 27, 0), (14, 9, 0), (27, 33, 0), (6, 7, 0), (33, 38, 0), (9, 14, 0),
        (38, 43, 0), (42, 48, 0), (43, 42, 0), (14, 19, 0), (42, 46, 0), (19, 23, 0),
        (46, 45, 0), (23, 17, 0), (45, 49, 0), (17, 12, 0), (49, 39, 0), (12, 11, 0),
        (39, 45, 0), (11, 6, 0), (45, 46, 0), (6, 5, 0), (46, 42, 0), (5, 11, 0),
        (42, 38, 0), (11, 10, 0), (38, 44, 0), (48, 44, 3), (13, 19, 0), (10, 11, 0),
        (19, 13, 0), (11, 5, 0), (13, 18, 0), (5, 6, 0), (18, 23, 0), (6, 11, 0),
        (23, 28, 0), (7, 13, 0), (28, 29, 0), (11, 17, 0), (29, 49, 0), (13, 7, 0),
        (49, 39, 0), (17, 11, 0), (39, 38, 0), (11, 6, 0), (38, 42, 0), (6, 5, 0),
        (42, 46, 0), (5, 10, 0), (46, 47, 0), (7, 6, 0), (47, 42, 0), (53, 48, 0),
        (42, 38, 0), (10, 30, 0), (38, 39, 0), (30, 34, 0), (39, 38, 0), (48, 42, 0),
        (38, 43, 0),
    )
    history = [
        [(k + 1) % 2, i, j, result, *((58, 3) if k == 8 else (-1, -1))]
        for k, (i, j, result) in enumerate(events)
    ]
    v = reconstruct(own, 0, 1, history)
    assert v.quiet == 33
    g = Guard(v, Evidence(v.history))
    assert g.known[8] == {5, 6, 7, 8, 11}
    choices = [(34, 38), (42, 48), (34, 14)]
    assert set(choices) <= set(v.actions)
    # Assuming a weak defender at 8 makes 6 -> 8 -> 3 seem faster.
    assert not any(raids(g.possible, v.quiet, choices))
    assert screened(v, g, 43, choices) == [(42, 48)]
    torch.set_num_threads(1)
    for label in ("TACTIC-012", "TACTIC-016"):
        if label not in BUNDLED:
            continue
        model = load_actor(BUNDLED[label])
        model.search.contain = True
        weights = probabilities(model, v)
        assert v.actions[weights.index(max(weights))] == (42, 48)
