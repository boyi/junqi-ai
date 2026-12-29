from types import SimpleNamespace

import numpy as np
import pytest

from scripts.mine_access import access, holds, reachable
from scripts.mine_report import bounds


@pytest.mark.parametrize(
    ("location", "clock", "label"),
    [(None, 0, "gone"), (56, 0, "hq"), (33, 68, "clock"), (33, 5, "far")],
)
def test_unavailable_reasons(location, clock, label):
    board = [0] * 60
    board[0], board[5] = -13, 9
    if location is not None:
        board[location] = 1
    v = SimpleNamespace(board=board, quiet=clock, actions=[(5, 0)])
    assert access(v, (5, 0)) == label


def test_reply_can_cut_off_the_engineer():
    board = [0] * 60
    board[0], board[5], board[10] = -13, 1, -13
    assert reachable(board, 0)
    assert not holds(board, 0, {0: {1, 11}, 10: {2, 11}})
    board[10] = 0
    board[52] = -13
    assert holds(board, 0, {0: {1, 11}, 52: {2, 11}})
    assert not holds(board, 0, {0: {1, 11}, 52: {11}})


def test_bootstrap_keeps_all_targets_on_one_board_together():
    scores = np.array([[1.0, -1.0], [-1.0, 1.0]])
    lo, hi = bounds([1, 1], scores, 2)
    assert np.all(lo == 0) and np.all(hi == 0)
