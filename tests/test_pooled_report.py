"""Each paired change must join to exactly one trace, continuation and attack audit."""

from copy import deepcopy

import pytest

from scripts.report_pooled import decisions, held_summary


def test_join_uses_decision_key_and_signed_counterfactuals():
    key = dict(folder="test", game=1, ply=10)
    moves = [[20, 25], [21, 26]]
    common = dict(key, moves=moves, actual_relay=[False, True], delta=-1)
    trace = dict(key, moves=moves, rotated=moves * 2)
    race = dict(key, actual_loss=[False, True], actual_win=[False, False])
    effect = dict(key, score=[0.8, 0.2], risks=[0, 0.5], observed=[1, 0],
                  continued=[[1, 0.5], [0.5, 0]])
    result = decisions([common], [trace], [effect], [race])
    assert result["consistent"]["down"] == 1 and result["danger"]["only_new"] == 1
    assert result["unstable"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        decisions([common, common], [trace], [effect], [race])
    with pytest.raises(ValueError, match="unmatched"):
        decisions([common], [trace], [effect], [dict(race, game=2)])
    with pytest.raises(ValueError, match="delta"):
        decisions([common], [trace], [dict(effect, observed=[0, 1])], [race])
    with pytest.raises(ValueError, match="choice"):
        decisions([common], [dict(trace, moves=moves[::-1])], [effect], [race])


def test_equal_game_weighting_and_consistent_teacher_inputs():
    row = dict(source=0, game=1, ply=2, scores=[1, 0], risk=[0, 1],
               old=[[0.9, 0], [0.1, 1]], new=[[0.1, 0], [0.9, 1]])
    trial = dict(move=[5, 10], count=20, control=dict(short=False, score=0),
                 search=dict(short=True, score=1))
    a = dict(source=0, game=1, ply=2, actions=2, trials=[trial, dict(trial, move=[20, 25])])
    b = dict(a, game=2, trials=[dict(trial, search=trial["control"])])
    labels, panel = [row, dict(row, game=2)], [a, b]
    result = held_summary(labels, panel, panel, 42)
    assert result["means"][0] == pytest.approx([0.01, 0.01, 0, 1])
    assert result["delta95"][0][-1] == result["delta95"][1][-1] == -1
    assert result["intervention"]["totals"]["score"] == [0, 2, 2]
    assert result["intervention"]["score_per_game"] == [0, 0.5, 0.5]
    other = deepcopy(panel)
    other[1]["trials"][0]["count"] -= 1
    with pytest.raises(ValueError, match="different intervention"):
        held_summary(labels, panel, other, 42)
    with pytest.raises(ValueError, match="mismatched"):
        held_summary(labels[::-1], panel, panel, 42)
