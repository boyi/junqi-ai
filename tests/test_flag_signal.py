"""Masked regression positions from new machine games. No future moves or enemy ranks."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from junqi import challenge119
from junqi.envs.game import bucket, reconstruct
from junqi.formation_pool import SPLITS
from junqi.models import flag_signal as signal
from scripts import flag_signal_fit as fit
from scripts import flag_signal_games as schedule
from scripts import flag_signal_guard as guard
from scripts import flag_signal_narrow as narrow
from scripts import flag_signal_rows as rows
from scripts.branch_audit import unchanged
from scripts.flag_location_rows import games

PROBES = json.loads(Path(__file__).with_name("flag_signal_probe.json").read_text())
CASES = json.loads(Path(__file__).with_name("flag_signal_cases.json").read_text())


@pytest.fixture(scope="module")
def actor():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).exists() for name in challenge119.FILES):
        pytest.skip("needs frozen weights")
    games.ev.web.setup()
    return games.ev.web.player.actor


def view(c):
    assert not any(c["own"][:30])
    return reconstruct(c["own"], 0, c["key"][3], c["history"])


def test_train_rejects_holdouts():
    for split in ("test", "archive", "confirm"):
        with pytest.raises(ValueError, match="development"):
            fit.train([{"key": [k]} for k in ("train", "dev", split)])


def test_families_stay_together():
    for split in ("train", "dev", "test", "confirm"):
        b, twin = next(schedule.families(split, "mirror", 1))
        assert b != twin and twin == signal.swap(b)
        allowed = SPLITS.get(split, SPLITS["test"])
        for half in (b[30:], [-x for x in b[29::-1]], [-x for x in twin[29::-1]]):
            assert bucket(half) in allowed


def test_refuse_conflict_at_equal_odds():
    assert guard.support(0.9, 0.4, -0.5) < 0
    assert guard.support(0.1, 0.4, -0.2) < 0
    assert guard.support(0.9, 0.4, 0) == pytest.approx(0.2)


@pytest.mark.parametrize("case", CASES)
def test_defender_input_and_reply(case):
    v = view(case)
    pairs = list(signal.hypotheses(v, 1))
    assert len(pairs) == 8
    for a, b, k in pairs:
        t = len(a.history)
        event = case["history"][t]
        assert event[0] == 1 and a.actions[k] == (59 - event[1], 59 - event[2])
        assert b.actions == a.actions
        assert a.board[58] == b.board[56] == 12
        assert all(x in (-12, -13) or x >= 0 for x in a.board + b.board)
        assert {i for i in range(60) if a.board[i] != b.board[i]} == {56, 58}
    bad = list(v.board)
    bad[1] = -11
    with pytest.raises(ValueError, match="unmasked"):
        list(signal.hypotheses(replace(v, board=tuple(bad)), 1))


@pytest.mark.parametrize("case", CASES)
def test_same_private_history_same_proposal(case, actor):
    v = view(case)
    model = guard.load()
    old = tuple(case["old"])
    plan = guard.proposal(actor, model, v, old)
    b = next(signal.draws(v, 1, 18709))
    f = case["key"][3]
    for army in (b, signal.swap(b)):
        for args in unchanged(v, army, f, case["history"]):
            restored = reconstruct(*args)
            assert guard.proposal(actor, model, restored, old) == plan
        # The first decision must not consume the contact result or suffix.
        g = {"board": army, "key": case["key"], "events": [*case["history"], [0, *old]]}
        assert rows.opportunity(g) == (v, old)
    if case["key"][1] == "edge":
        assert plan["p"] < 0.05 and not plan["accepted"]
    else:
        # Frozen diagnostic failure. This candidate cannot ship as-is.
        assert plan["new"] == (6, 7) and plan["accepted"]
        assert plan["gains"] == [0.0, 0.25]


@pytest.mark.parametrize("case", PROBES)
def test_probe_only_when_both_models_favor_target(case, actor):
    v = view(case)
    f = case["key"][3]
    models = (
        guard.load(),
        json.loads(
            (Path(__file__).resolve().parents[1] / "configs/cover186.json").read_text()
        ),
    )
    old = tuple(case["old"])
    plan = narrow.probe(actor, models, v, old)
    if case["key"][1] == "175":
        assert old == (8, 6) and plan["new"] == (8, 3)
        assert min(plan["estimates"]) > 0.5
    else:
        assert guard.proposal(actor, models[0], v, old)["accepted"]
        assert plan is None
    # The proposal cannot know if the flag is really in the target HQ.
    b = next(signal.draws(v, 1, 18703))
    for army in (b, signal.swap(b)):
        for args in unchanged(v, army, f, case["history"]):
            assert narrow.probe(actor, models, reconstruct(*args), old) == plan
    assert narrow.probe(actor, models, v, (8, 3)) is None
