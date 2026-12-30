"""Protect the occupied flag approach when another piece can do the job."""

import json
from pathlib import Path

import pytest
import torch
from junqi._engine import extended_defence

from junqi.envs.game import reconstruct, rotate
from junqi.search.rescue import Defence
from junqi.search.siege import SiegePlayer, prove

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


def mirror(events):
    return [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, x, y in events
    ]


def sentry_case():
    x = json.loads(Path(__file__).with_name("sentry_case.json").read_text())
    own = [0] * 30 + x["own"]
    return own, x["events"], reconstruct(own, 0, 0, x["events"])


def test_keep_sentry_only_with_the_same_defensive_horizon():
    from junqi.search.sentry import retain
    from junqi.search.siege import Plan

    _, _, v = sentry_case()
    d = Defence(v)
    start = Plan((57, 52), 3, 4)
    other = retain(v, start)
    assert other == Plan((47, 52), 3, 4)
    assert v.board[other.move[0]] == v.board[start.move[0]] == 3
    assert retain(v, other) == other
    assert retain(v, Plan((57, 52), 0, 0)).move == (57, 52)
    # Either company commander can hold for four, but neither can hold for five.
    for q in (start, other):
        assert prove(v, d, q.move, 4, True)
        assert prove(v, d, q.move, 5, False)
    assert retain(v, Plan((57, 52), 4, 5)).move == (57, 52)


@pytest.mark.skipif(not BASE.is_file(), reason="requires frozen 061")
def test_secondary_version_leaves_l3_occupied_in_both_orientations():
    from junqi.search.sentry import SentryPlayer

    torch.set_num_threads(1)
    own, events, _ = sentry_case()
    primary = SiegePlayer(BASE)
    secondary = SentryPlayer(BASE)
    assert primary.step(own, 0, 0, events) == ((57, 52), 3)
    assert secondary.step(own, 0, 0, events) == ((47, 52), 3)
    assert secondary.step(own[::-1], 1, 1, mirror(events)) == (rotate((47, 52), 1), 3)


def test_quiet_draw_precedes_a_later_threat_but_not_immediate_blockade():
    board = [0] * 60
    board[1], board[35], board[56], board[59] = -13, -13, 12, 3
    ranks = [0] * 60
    ranks[1], ranks[35] = 1 << 12, 1 << 4
    # Put our last mobile piece next to the other empty headquarters.
    for d in (4, 5):
        assert extended_defence(board, ranks, 68, (59, 58), d, False, 10000)
        assert not extended_defence(board, ranks, 68, (59, 58), d, True, 10000)
        assert extended_defence(board, ranks, 69, (59, 58), d, True, 10000)
        assert not extended_defence(board, ranks, 69, (59, 58), d, False, 10000)
