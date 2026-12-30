import json
from dataclasses import replace
from pathlib import Path

import pytest

from junqi.envs.game import reconstruct
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from scripts.window_audit import worlds
from scripts.window_recall import recall
from scripts.window_report import totals


def case(key):
    row = json.loads(Path(__file__).with_name("window_cases.json").read_text())[
        str(key)
    ]
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])


def test_recall_covers_the_flag_against_all_possible_rail_attackers():
    v = case(91)
    old = (9, 13)
    new = (9, 54)
    d = Defence(v)
    assert d.guard.known[52] == set(range(4, 9))
    assert d.check(v.actions, 2, True) == {new}
    assert recall(v, old) == new and recall(v, new) == new
    assert recall(replace(v, quiet=68), old) == old
    for _, b in worlds(v, 2026):
        s = Simulation(b, v.history)
        assert recall(s.decision(), old) == new
        s.move(new)
        s.move((59 - 52, 59 - 53))
        assert (54, 53) in s.decision().actions
        s.move((54, 53))
        assert s.prefix[-1][3] == 1


def test_do_not_generalise_to_a_different_piece_or_a_hidden_engineer():
    v = case(58)
    assert Defence(v).check(v.actions, 2, True) == {(47, 52)}
    old = (26, 21)
    assert recall(v, old) == old
    with pytest.raises(ValueError, match="invalid proposal"):
        recall(v, (26, 26))


def test_empty_branches_keep_four_scores_and_mismatched_keys_are_rejected():
    r = {"key": [1], "pair": [{"result": [1, "flag"]}, {"result": [2, "quiet"]}]}
    s = {"key": [1], "games": []}
    assert all(x == [0, 0.5, 1, 0.5] for x in totals(r, s, s).values())
    with pytest.raises(ValueError, match="mismatch"):
        totals(r, s, dict(s, key=[2]))
    with pytest.raises(ValueError, match="invalid seat"):
        totals(r, s, dict(s, games=[{"side": 2, "first": 0}]))
