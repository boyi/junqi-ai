"""Evidence for a tactical change must survive masking and be fit for public display."""

import json
from pathlib import Path

import pytest

from junqi.envs.game import Memory
from scripts import arbiter_report as report
from scripts import arbiter_study as study


def test_masks_require_unique_checks_and_completion(tmp_path):
    path = tmp_path / "audit"
    row = json.dumps({"group": "155", "game": 54, "checked": [[39, 12, True]]}) + "\n"
    path.write_text(row + "done 1\n")
    assert report.masks(path) == {("155", 54, 39): (12, True)}
    for text in (
        "",
        row,
        row + "done 0",
        row + row + "done 1",
        row.replace("12", "0") + "done 1",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            report.masks(path)
    path.write_text("done 0\n")
    assert report.masks(path) == {}


def test_quietly_dropping_a_selected_fork_invalidates_the_report():
    g = {"group": "155", "game": 54}
    offer = {
        "hit": [53, 50],
        "wait": [39, 34],
        "movers": 9,
        "initial": [53, 50],
        "ranked": [53, 50],
        "gains": [0.03] * 8,
        "risks": [0.0] * 8,
    }
    screen = {**g, "base": 0, "rows": [{"at": 39, "offer": offer}]}
    rec = {**g, "base": 0, "changes": []}
    with pytest.raises(ValueError, match="missing change"):
        report.validate(g, screen, rec, {("155", 54, 39): (12, True)})


def test_masks_are_bound_to_the_action():
    g = {"group": "155", "game": 54}
    screen = {**g, "base": 0, "rows": []}
    rec = {**g, "base": 0, "changes": [{"at": 39}]}
    for masks in ({}, {("155", 54, 39): (12, False)}):
        with pytest.raises(ValueError, match="unverified"):
            report.validate(g, screen, rec, masks)
    with pytest.raises(ValueError, match="wrong result key"):
        report.validate(g, screen, dict(rec, base=1), {})


@pytest.mark.parametrize("case", ["147", "150"])
def test_private_study_rejects_hidden_data_or_modified_events(case):
    p = Path(__file__).with_name("arbiter_views.json")
    row = json.loads(p.read_text())[case]
    own, h = row["own"], row["events"]
    mem = Memory([0] * 30 + own, 0, row["first"])
    active = []
    for e in h:
        active.append(None if e[0] else len({m[0] for m in mem.decision().actions}))
        mem.push(e)
    line = {"moves": h, "score": 0, "active": active}
    study.public_line(own, line)
    for changed in (
        dict(line, board=[]),
        dict(line, active=active[1:]),
        dict(line, active=[99] + active[1:]),
        dict(line, moves=[h[0] + [8]] + h[1:]),
        dict(line, moves=[h[0][:5] + [1]] + h[1:]),
        dict(line, moves=[h[0], h[0]] + h[2:]),
    ):
        with pytest.raises(ValueError):
            study.public_line(own, changed)


def test_study_requires_all_draws_in_original_order(tmp_path):
    path = tmp_path / "cases"
    rows = [
        json.dumps({"case": k, "draw": i, "result": 2, "scores": [0, 0.5]})
        for k in study.NOTES
        for i in range(12)
    ]
    path.write_text("\n".join(rows))
    assert set(study.outcomes(path)) == set(study.NOTES)
    for bad in (rows[:-1], rows[::-1], rows + rows[-1:]):
        path.write_text("\n".join(bad))
        with pytest.raises(ValueError):
            study.outcomes(path)
