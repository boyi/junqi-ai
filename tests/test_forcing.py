"""Use the real referee to challenge information-set proofs with every legal reply."""

from collections import defaultdict
from random import Random

import pytest

from junqi._engine import Game, attack_support, forced_lines


def position(pieces):
    board = [0] * 60
    for i, rank in pieces.items():
        board[i] = rank
    return board


def domains(worlds):
    view = [-13 if x < 0 else x for x in worlds[0]]
    ranks = [0] * 60
    for board in worlds:
        assert [-13 if x < 0 else x for x in board] == view
        for i, rank in enumerate(board):
            if rank < 0:
                ranks[i] |= 1 << -rank
    return view, ranks


def exhaustive(worlds, path, move, remaining):
    """Branch on observed events, with no access to the proof's internal state."""
    groups = defaultdict(list)
    for board in worlds:
        def play():
            g = Game.position(board, 0)
            for action in path:
                g.step(action)
            return g, tuple(g.step(move))

        g, attack = play()
        if g.is_terminal():
            assert g.result()[0] == 0
            continue
        assert remaining > 1
        for reply in g.get_legal_actions():
            h, _ = play()
            event = tuple(h.step(reply))
            assert not h.is_terminal()
            groups[attack, event].append((board, h.get_global_state()))
    for (_, reply), states in groups.items():
        actual = [state[0] for _, state in states]
        quiet, = {state[2] for _, state in states}
        # All compatible worlds giving this reply MUST share a next choice.
        depth, choices = forced_lines(*domains(actual), quiet, remaining - 1)
        assert 0 < depth < remaining
        exhaustive([board for board, _ in states], [*path, move, reply[1:3]], choices[0], depth)


def test_distinct_hidden_flags_do_not_permit_two_incompatible_followups():
    worlds = [position({58: 12, 7: 6, 17: -4, f: -12, 4 - f: -11}) for f in (1, 3)]
    board, masks = domains(worlds)
    assert attack_support(board, 0, worlds, [(7, 2)]) == [(2, False)]
    assert forced_lines(board, masks, 0, 4) == (0, [])
    for w in worlds:
        assert (7, 2) in forced_lines(*domains([w]), 0, 2)[1]


def test_legal_flag_race_clock_and_bomb_handoff():
    base = {58: 12, 1: -12, 7: 6}
    clean = domains([position({**base, 17: -4})])
    assert (7, 2) in forced_lines(*clean, 67, 2)[1]
    for q in (68, 69):
        assert forced_lines(*clean, q, 4) == (0, [])
    danger = domains([position({**base, 53: -4})])
    assert not forced_lines(*danger, 0, 4)[1]
    # A capture resets the clock. The bomb can sacrifice itself and let a
    # different unit finish even on the last turn before the draw.
    worlds = [position({58: 12, 1: -12, 6: -11, 5: 4, 7: 10, 38: -r}) for r in (2, 6)]
    depth, wins = forced_lines(*domains(worlds), 69, 3)
    assert depth == 3 and (7, 6) in wins
    exhaustive(worlds, [], (7, 6), depth)


def test_validate_hidden_domains_worlds_and_proposals():
    world = position({58: 12, 1: -12, 7: 6, 17: -4})
    board, masks = domains([world])
    for bad in (world, [0] * 60):
        with pytest.raises(ValueError):
            forced_lines(bad, masks, 0, 3)
    for q, depth in ((70, 1), (0, 0), (0, 5)):
        with pytest.raises(ValueError):
            forced_lines(board, masks, q, depth)
    masks[17] = 0
    with pytest.raises(ValueError):
        forced_lines(board, masks, 0, 3)
    with pytest.raises(ValueError):
        attack_support(board, 0, [world], [(7, 60)])
    for bad in ([], [board], [[0] * 60], [world[:7] + [5] + world[8:]]):
        with pytest.raises(ValueError):
            attack_support(board, 0, bad, [(7, 2)])


def test_exhaustive_continuations_include_engineer_replies_and_hidden_combats():
    rng = Random(2401)
    checked = 0
    for _ in range(120):
        flag = rng.choice([1, 3])
        x, y, z = rng.sample(range(5, 21), 3)
        u = rng.randrange(26, 51)
        own = {58: 12, flag: -12, x: rng.randint(1, 10), y: rng.randint(1, 10)}
        worlds = [position({**own, z: -r, u: -s}) for r, s in (
            (rng.randint(1, 10), 1), (rng.randint(1, 10), 4)
        )]
        depth, choices = forced_lines(*domains(worlds), 0, 3)
        for move in choices:
            exhaustive(worlds, [], move, depth)
            checked += depth > 1
    assert checked >= 5
