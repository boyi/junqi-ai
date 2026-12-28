"""Independent public-event minimax and frozen regression prefixes for 036."""

import json
from collections import defaultdict
from pathlib import Path
from random import Random

import pytest
from junqi._engine import Game, defence_lines

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.rescue import Defence, defend
from scripts.check_draws import choose
from scripts.safe_replay import invariant


def position(pieces):
    board = [0] * 60
    for cell, rank in pieces.items():
        board[cell] = rank
    return board


def bounds(worlds, moves, depth, hold, quiet=0):
    masked = [-13 if r < 0 else r for r in worlds[0]]
    ranks = [0] * 60
    for board in worlds:
        assert masked == [-13 if r < 0 else r for r in board]
        for i, rank in enumerate(board):
            if rank < 0:
                ranks[i] |= 1 << -rank
    return defence_lines(masked, ranks, quiet, moves, depth, hold)


def referee(board, path):
    game = Game.position(board, 0)
    for action in path:
        game.step(action)
    return game


def survives(worlds, path, move, depth):
    """All distinct replies, then one shared choice per observable history."""
    groups = defaultdict(list)
    for board in worlds:
        g = referee(board, path)
        event = tuple(g.step(move))
        if g.is_terminal():
            if g.result()[0] == 1:
                return False
            continue
        for reply in g.get_legal_actions():
            next_game = referee(board, [*path, move])
            response = tuple(next_game.step(reply))
            if next_game.is_terminal():
                if next_game.result()[0] == 1:
                    return False
            elif depth > 1:
                groups[event, response].append(board)
    for (_, response), group in groups.items():
        events = [*path, move, response[1:3]]
        actions = referee(group[0], events).get_legal_actions()
        if not any(survives(group, events, m, depth - 1) for m in actions):
            return False
    return True


def test_forcing_and_defence_certificates_against_independent_referee():
    rng = Random(45360)
    certified = [0, 0]
    for _ in range(20):
        a, b, c = rng.sample([45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 57, 59], 3)
        pieces = {1: -12, 58: 12, a: rng.randint(1, 10), 35: 3}
        worlds = [
            position({**pieces, b: -rank, c: -other})
            for rank, other in [(rng.randint(1, 10), 1), (rng.randint(1, 10), 7)]
        ]
        actions = Game.position(worlds[0], 0).get_legal_actions()
        sample = rng.sample(actions, min(3, len(actions)))
        for d in (1, 2):
            lost = bounds(worlds, sample, d, False)
            held = bounds(worlds, sample, d, True)
            for move, loss, hold in zip(sample, lost, held, strict=True):
                assert not (loss and hold)
                if loss:
                    assert all(not survives([board], [], move, d) for board in worlds)
                    certified[0] += 1
                if hold:
                    assert survives(worlds, [], move, d)
                    certified[1] += 1
    assert min(certified) > 5


def test_draw_deadline_flag_race_and_invalid_inputs():
    worlds = [position({58: 12, 1: -12, 53: -8, 35: 4})]
    moves = [(35, 30)]
    assert bounds(worlds, moves, 1, False, 68) == [True]
    assert bounds(worlds, moves, 1, True, 69) == [True]
    assert bounds(worlds, moves, 1, False, 69) == [False]
    worlds[0][6] = 1
    assert bounds(worlds, [(6, 1)], 3, True) == [True]
    assert bounds(worlds, [(6, 1)], 3, False) == [False]
    for move, depth, quiet in [
        ((35, 58), 1, 0),
        ((61, 2), 2, 0),
        ((35, 30), 0, 0),
        ((35, 30), 4, 0),
        ((35, 30), 1, 70),
    ]:
        with pytest.raises(ValueError):
            bounds(worlds, [move], depth, True, quiet)


def test_blockade_precedes_draw_and_uncertainty_is_not_safety():
    # A quiet move into the other HQ immobilizes the last piece. Its loss
    # still requires the opponent to have at least one legal move.
    board = position({1: -12, 58: 12, 55: 4, 35: -5})
    assert bounds([board], [(55, 56)], 1, False, 68) == [True]
    assert bounds([board], [(55, 56)], 1, True, 68) == [False]
    assert bounds([board], [(55, 56)], 1, True, 69) == [True]
    worlds = [position({1: -12, 58: 12, 53: -r, 35: 2}) for r in (1, 11)]
    assert bounds(worlds, [(35, 30)], 1, True) == [False]
    assert bounds(worlds, [(35, 30)], 1, False) == [False]


CASES = json.loads(Path(__file__).with_name("rescue_cases.json").read_text())


def view(case, side):
    events = case["events"]
    own = [0] * 30 + case["own"]
    if side:
        own.reverse()
        events = [
            [1 - p, 59 - i, 59 - j, result, 59 - b if b >= 0 else b, 59 - r if r >= 0 else r]
            for p, i, j, result, r, b in events
        ]
    return reconstruct(own, side, events[0][0], events)


@pytest.mark.parametrize("name", CASES)
def test_rescue_reconstructs_for_both_colours_even_with_zero_prior(name):
    case = CASES[name]
    v = view(case, 0)
    assert v == view(case, 1)
    old, new = tuple(case["old"]), tuple(case["new"])
    proof = Defence(v)
    depth, reason, alternatives = proof.alternatives(old)
    assert (depth, reason) == (case["depth"], case["reason"])
    assert new in alternatives and old not in alternatives
    if name == "block":
        assert alternatives <= proof.guard.hangs
    if name == "continue":
        earlier, played = proof.past(1)
        assert earlier.v == view(CASES["escape"], 0)
        assert played == tuple(CASES["escape"]["new"])
        assert not proof.check([old], 2, False)
    prior = [float(m == old) for m in v.actions]
    weights = defend(v, proof.guard, prior, prior)
    assert sum(weights) == 1 and v.actions[weights.index(1)] in alternatives
    base = Path(__file__).parents[1] / "junqi/web/tactic035.pt"
    actor = load_actor(base if base.exists() else base.with_name("tactic010.pt"))
    if base.exists():
        assert choose(actor, v) == old
    actor.search.verify = True
    actor.search.rescue = True
    dist = invariant(actor, v, Random(321))
    if base.exists():
        assert v.actions[dist.index(max(dist))] == new


def test_pairing_rejects_unmatched_games_before_scoring():
    from scripts.rescue_replay import first_change

    left = dict(initial=[1], first=0, players=["new", "old"], events=[])
    right = dict(left, players=left["players"][::-1])
    assert first_change(left, right, None, None, None) is None
    for patch in (dict(initial=[2]), dict(first=1), dict(players=left["players"])):
        with pytest.raises(ValueError, match="swap"):
            first_change(left, {**right, **patch}, None, None, None)


def test_do_not_commit_for_a_losing_move_the_base_never_selected():
    case = json.loads(Path(__file__).with_name("rescue_counterexample.json").read_text())
    v = view(case, 0)
    proof = Defence(v)
    move = tuple(case["old"])
    broad = proof.alternatives(move)
    assert broad[:2] == (2, "follow")
    assert tuple(case["broad"]) in broad[2]
    earlier, played = proof.past(1)
    assert played == (52, 51)
    assert earlier.check(earlier.v.actions, 3, False)
    assert not earlier.check([played], 3, False)
    seen = []

    def base(old):
        seen.append(old)
        return played

    assert proof.alternatives(move, base) is None
    assert seen == [earlier.v]
    path = Path(__file__).parents[1] / "junqi/web/tactic035.pt"
    if path.exists():
        actor = load_actor(path)
        actor.search.rescue = True
        assert choose(actor, v) == tuple(case["broad"])
        actor.search.committed = True
        assert actor.search.baseline_move(actor, earlier.v) == played
        assert choose(actor, v) == tuple(case["strict"]) == move
        invariant(actor, v, Random(362))


def test_actual_escape_is_still_followed_on_a_fresh_policy_instance():
    v = view(CASES["continue"], 1)
    earlier, played = Defence(v).past(1)
    old = tuple(CASES["escape"]["old"])
    assert earlier.check([old], 3, False) and earlier.check([played], 3, True)
    proposal = tuple(CASES["continue"]["old"])
    report = Defence(v).alternatives(proposal, lambda _: old)
    assert report[:2] == (2, "follow")
    path = Path(__file__).parents[1] / "junqi/web/tactic035.pt"
    if path.exists():
        actor = load_actor(path)
        actor.search.rescue = actor.search.committed = True
        assert choose(actor, v) == tuple(CASES["continue"]["new"])
        assert actor.search.baseline_move(actor, v) == proposal


def test_one_extra_turn_and_two_distinct_blockade_replies():
    # A distant approach takes three opposing turns. In the second
    # example sacrificing one platoon keeps the other free to retreat.
    worlds = [position({1: -12, 58: 12, 45: -rank, 33: 2}) for rank in (7, 8)]
    quiet = (33, 32)
    assert bounds(worlds, [quiet], 2, True) == [True]
    assert bounds(worlds, [quiet], 3, False) == [True]
    assert survives(worlds, [], quiet, 2)
    assert all(not survives([board], [], quiet, 3) for board in worlds)
    base = {56: 12, 51: 11, 55: 11, 57: 11, 58: 7, 46: 2, 59: 2, 1: -12}
    worlds = [position({**base, 25: -r, 53: -s}) for r in (2, 4) for s in (8, 9)]
    lose, hold = (46, 50), (59, 54)
    assert bounds(worlds, [lose, hold], 2, False) == [True, False]
    assert bounds(worlds, [lose, hold], 2, True) == [False, True]
    assert all(not survives([b], [], lose, 2) for b in worlds)
    assert survives(worlds, [], hold, 2)
