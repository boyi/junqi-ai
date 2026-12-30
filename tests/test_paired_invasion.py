import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from junqi.envs.game import reconstruct
from scripts.paired_invasion import retreat
from scripts.safe_replay import alternate


def raid():
    z = json.loads(Path(__file__).with_name("paired_raid.json").read_text())
    assert (
        set(z) == {"first", "events", "own"}
        and len(z["own"]) == 30
        and min(z["own"]) >= 0
    )
    return reconstruct([0] * 30 + z["own"], 0, z["first"], z["events"])


def test_save_rear_defender_under_identical_observations():
    v = raid()
    assert v.history[-1][:4] == (1, 5, 50, 0)
    assert retreat(v, (14, 19)) == (51, 46)
    ranks = set()
    for board, u in alternate(v, Random(88121)):
        assert u == v
        assert retreat(u, (14, 19)) == (51, 46)
        ranks.add(board[5])
    assert len(ranks) >= 2


def test_no_retreat_over_a_capture_or_own_defence():
    v = raid()
    for m in [(33, 50), (51, 50), (51, 46), (47, 46)]:
        assert retreat(v, m) == m
    u = replace(v, history=())
    assert retreat(u, (14, 19)) == (14, 19)


def test_require_private_information_and_legal_reference():
    v = raid()
    with pytest.raises(ValueError):
        retreat(v, (50, 51))
    b = list(v.board)
    b[50] = -9
    with pytest.raises(ValueError, match="unmasked"):
        retreat(replace(v, board=tuple(b)), (14, 19))
