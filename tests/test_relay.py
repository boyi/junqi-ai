"""Compare the fast tactical check with full legal defence enumeration."""

from random import Random

import pytest

from junqi._engine import Game, raids, relays
from junqi.search.relay import safer


def position():
    # If our division leaves, an engineer can clear the mine. Even after
    # recapture the piece sheltered in the camp can take over.
    board = [0] * 60
    board[58], board[1] = 12, -12
    board[28], board[48] = -1, -5
    board[49], board[51], board[52] = 7, 4, 2
    board[53] = board[57] = board[59] = 11
    return board


def exhaustive(board, quiet, move):
    """Use the referee for every reply. Only restrict attacker destinations."""
    flag = board.index(12)
    targets = [range(45, 60), (flag, flag - 1, flag + 1, flag - 5), (flag,)]

    def step(board, clock, side, action, depth):
        g = Game.position(board, side)
        event = g.step(action)
        if g.is_terminal():
            return g.result()[0] == 1
        clock = 0 if event[3] else clock + 1
        if clock == 70:
            return False
        b = g.get_global_state()[0]
        if side:
            return all(step(b, clock, 0, a, depth + 1) for a in g.get_legal_actions())
        return any(
            step(b, clock, 1, a, depth)
            for a in g.get_legal_actions() if a[1] in targets[depth]
        )

    return step(board, quiet, 0, move, 0)


def mirror(i):
    return 5 * (i // 5) + 4 - i % 5


def test_engineer_handoff_and_defensive_counterplay():
    actions = [(49, 14), (49, 44), (49, 54), (49, 34)]
    b = position()
    assert not any(raids(b, 0, actions))
    assert relays(b, 0, actions) == [True, False, False, False]
    mirrored = [b[mirror(i)] for i in range(60)]
    assert relays(mirrored, 0, [(mirror(i), mirror(j)) for i, j in actions]) == relays(b, 0, actions)
    assert relays(b, 69, actions) == [False] * 4
    for cell, rank in [(6, 2), (51, 5), (52, 6), (48, 0), (28, -2)]:
        changed = b.copy()
        changed[cell] = rank
        assert relays(changed, 0, actions) == [False] * 4
    with pytest.raises(ValueError, match="illegal"):
        relays(b, 0, [(28, 53)])
    with pytest.raises(ValueError, match="quiet"):
        relays(b, 70, actions)
    b[28] = -13
    with pytest.raises(ValueError, match="piece"):
        relays(b, 0, actions)


def test_quiet_and_blockade_have_referee_precedence():
    b = [0] * 60
    b[1], b[56], b[45], b[33] = -12, 12, -8, 2
    for clock, expected in [(64, True), (65, False), (69, False)]:
        assert relays(b, clock, [(33, 32)]) == [expected]
        assert exhaustive(b, clock, (33, 32)) == expected
    # A quiet ply 70 which blocks the last piece is still a win.
    b = [0] * 60
    b[1], b[56] = -12, 12
    b[47], b[42], b[48], b[52], b[41] = 2, -1, -1, 11, -1
    # Move the only other mobile piece into the spare HQ on the root ply.
    b[53] = 2
    assert exhaustive(b, 68, (53, 58))
    assert relays(b, 68, [(53, 58)]) == [True]


def test_three_attack_moves_against_all_replies():
    rng = Random(2101)
    counts = [0, 0]
    for i in range(96):
        b = position()
        for x, pool in [(48, (0, -2, -5, -8)), (28, (-1, -1, -3)), (51, (0, 2, 4, 7)),
                        (52, (0, 2, 6, 10)), (53, (0, 3, 10, 11)), (54, (0, -2, 4))]:
            b[x] = rng.choice(pool)
        clock = [0, 64, 65, 66, 67, 68, 69, 0][i % 8]
        actions = Game.position(b, 0).get_legal_actions()
        select = rng.sample(actions, min(len(actions), 3))
        expected = [exhaustive(b, clock, m) for m in select]
        assert relays(b, clock, select) == expected
        for solo, total in zip(raids(b, clock, select), expected, strict=True):
            assert not solo or total
            counts[int(total)] += 1
    assert min(counts) > 0


def test_reduction_must_not_trade_for_a_single_attacker_breach():
    assert safer([1, 1], [5, 0], 0, 1)
    assert not safer([1, 2], [5, 0], 0, 1)
    assert not safer([1, 0], [5, 5], 0, 1)
