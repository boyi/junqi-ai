import pytest

from scripts.support_report import scores, summary


def test_signs_are_paired_by_layout():
    x = summary([[1.0] * 4, [1.0] * 4])
    assert x["wdl"] == [8, 0, 0] and x["p"] == 0.5 and x["ci"] == [1.0, 1.0]
    with pytest.raises(ValueError):
        summary([[1.0, 0.0, 0.5]])


def test_unchanged_seats_count_at_original_outcome():
    row = {"key": 1, "pair": [{"result": [0]}, {"result": [2]}]}
    result = scores(row, {"key": 1, "changes": []}, "changes")
    assert result == [1, 0.5, 0, 0.5]
    stats = summary([result])
    assert stats["first"] == 0.75 and stats["second"] == 0.25
    assert stats["score"] == 0.5 and stats["p"] == 1
    with pytest.raises(ValueError):
        scores(row, {"key": 2, "changes": []}, "changes")
