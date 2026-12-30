import json
from pathlib import Path

import pytest

from junqi.envs.game import reconstruct
from junqi.search.rescue import Defence
from scripts.matched_cover import alternative, classify
from scripts.mine_flip import worlds


def exposed():
    data = json.loads(Path(__file__).with_name("matched_cover.json").read_text())
    assert set(data) == {"own", "first", "events"}
    assert len(data["own"]) == 30 and min(data["own"]) >= 0
    return reconstruct([0] * 30 + data["own"], 0, data["first"], data["events"])


def test_flag_file_public_defence_survives_hidden_target_swaps():
    v = exposed()
    expected = [(31, 52), (33, 52)]
    for _, u in worlds(v, 8, 86114):
        assert u == v
        assert classify(u, (14, 9), (14, 34)) == ("other", expected)
        assert not Defence(u).check(u.actions, 2, False)


def test_flag_file_direction_and_legal_actions():
    v = exposed()
    assert classify(v, (31, 52), (14, 34))[0] == "dropped"
    assert classify(v, (14, 34), (31, 52))[0] == "gained"
    assert classify(v, (31, 52), (33, 52))[0] == "both"
    for m in [(14, 34), (0, 59)]:
        with pytest.raises(ValueError, match="distinct"):
            classify(v, (14, 34), m)


def test_third_action_must_be_certified_and_leave_safe_choices_alone():
    v = exposed()
    prior = [float(m == (14, 34)) for m in v.actions]
    assert alternative(v, (14, 9), (14, 34), prior) in [(31, 52), (33, 52)]
    assert alternative(v, (14, 9), (31, 52), prior) == (31, 52)
