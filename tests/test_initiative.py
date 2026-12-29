"""One public choice across possible enemy armies."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from junqi.search import initiative as raid
from junqi.search.rescue import Defence
from junqi.search.short_plan import plan
from junqi.search.tree import Simulation
from scripts import initiative_pairs, refuge_pairs
from scripts.refuge_audit import losses, position
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

FILES = Path(__file__).parent


def example(turn):
    row = json.loads((FILES / "initiative_cases.json").read_text())[str(turn)]
    # Each public event stores from, to, result and optional flag reveals.
    # The side follows from the first player and the turn number.
    assert len(row["events"]) == turn - 1
    row["events"] = [
        [row["first"] ^ (t % 2), *action, *([-1, -1] if len(action) == 3 else [])]
        for t, action in enumerate(row["events"])
    ]
    return observe(row)


@pytest.fixture(scope="module")
def players():
    weights = FILES.parent / "experiments"
    folder = weights / "models"
    if not (weights / "061.pt").exists() or not all(
        (folder / (refuge_pairs.NAMES[k] + ".pt")).exists()
        for k in (*initiative_pairs.DUELS, "calibrated")
    ):
        pytest.skip("requires frozen 061 and initiative policies")
    initiative_pairs.setup(
        weights / "061.pt", folder, modes=(*initiative_pairs.DUELS, "calibrated")
    )
    return initiative_pairs.players


def test_forecast_reweights_differences_without_picking_per_army():
    mined = [True] * 4 + [False] * 12
    pairs = [(1, 0)] * 4 + [(0, 1)] * 12
    assert raid.weighted_delta(pairs, mined, 0.25) == 0.5
    assert raid.weighted_delta(pairs, mined, 0.75) == -0.5
    assert raid.weighted_delta(pairs[::-1], mined[::-1], 0.5) == 0


def test_no_credit_for_missing_stratum():
    assert raid.weighted_delta([(0, 1)] * 16, [False] * 16, 0.75) == -0.5
    assert raid.weighted_delta([(0, 1)] * 16, [True] * 16, 1.0) == 1
    with pytest.raises(ValueError):
        raid.weighted_delta([(0, 1)] * 15, [True] * 16, 0.5)
    with pytest.raises(ValueError):
        raid.weighted_delta([(0, 1)] * 16, [True] * 16, -0.1)


def test_higher_average_must_not_override_group_or_safety():
    trial = raid.Trial(
        ((0, 2, 1, 8), (0, 2, 15, 8)), (0, 4, 0, 0), (True, True, True, False)
    )
    assert raid.shortlist(trial) == 1
    assert raid.shortlist(replace(trial, safe=(True, False, True, False))) is None
    pairs = [(0, 1)] * 16 + [(0.5, 0.5)] * 16
    assert not raid.accept("late", [16, 16], [pairs])
    assert not raid.accept("floor", [1, 1], [[(0.5, 1)] * 32])


def test_only_two_movers_before_deadline():
    v = example(120)
    assert (7, 6) in raid.targets(v)
    assert not raid.targets(replace(v, quiet=67))
    assert not raid.targets(replace(v, actions=((7, 6), (7, 11))))
    assert raid.candidates(v, (7, 6), (7, 11)) == (1, [(7, 11), (7, 6)])


def test_flag_evidence_must_agree_across_samples(players):
    v = example(120)
    boards = raid.draw(players["base"].search, v, raid.TAGS[1])
    with pytest.raises(ValueError, match="groups"):
        raid.assess(v, boards[:16], [(7, 6)], 1)
    with pytest.raises(ValueError, match="contradicts"):
        raid.assess(v, boards, [(7, 6)], 3)


def test_commitment_is_executable_against_all_replies(players):
    v = example(120)
    search = players["base"].search
    boards = raid.draw(search, v, raid.TAGS[1])
    ms = [(7, 11), (7, 6)]
    check = raid.assess(v, boards, ms, 1)
    assert check.safe == (True, True)
    assert Defence(v).guard.known[1] == {12}
    winning = []
    for block in (0, 16):
        wins = []
        for b in boards[block : block + 16]:
            y = position(v, b)
            assert not losses(y, v.quiet, ms[1], 1)
            if plan([y], v.quiet, 2, ms[1]):
                wins.append(y)
        assert len(wins) == check.wins[block // 16][1]
        winning.extend(wins)
    assert len(winning) == 15
    assert plan(winning, v.quiet, 2, ms[1]) == ms[1]


@pytest.mark.parametrize(
    "turn,control,late,selected",
    [
        (120, (7, 11), (7, 6), (7, 6)),
        (109, (9, 14), (9, 4), (9, 14)),
        (92, (5, 11), (5, 0), (5, 11)),
    ],
)
def test_fixed_policy_under_hidden_replacement(players, turn, control, late, selected):
    v = example(turn)
    for mode, m in [("tie", control), ("late", late), ("initiative", selected)]:
        actor = players[mode]
        assert best(v, invariant(actor, v, Random(74000 + turn))) == m
        assert actor.search.refuge == mode


def test_confirmation_draw_failure_keeps_parent(players, monkeypatch):
    v = example(120)
    original = raid.draw

    def fail(search, v, tag):
        if tag == raid.TAGS[1]:
            raise ArithmeticError("infeasible")
        return original(search, v, tag)

    monkeypatch.setattr(raid, "draw", fail)
    assert best(v, invariant(players["initiative"], v, Random(74120))) == (7, 11)


def test_all_samples_share_view_and_original_flag(players):
    v = example(109)
    samples = raid.draw(players["base"].search, v, raid.TAGS[0])
    assert all(Simulation(b, v.history).decision() == v for b in samples)
    assert all(b[3] == -12 for b in samples)


@pytest.mark.parametrize(
    "turn, expected", [(74, (7, 8)), (185, (5, 10)), (120, (7, 6))]
)
def test_calibrated_short_risk(players, turn, expected):
    v = example(turn)
    actor = players["calibrated"]
    assert best(v, invariant(actor, v, Random(74050 + turn))) == expected
    if turn != 120:
        assert (
            best(v, invariant(players["initiative"], v, Random(74100 + turn)))
            != expected
        )
        assert best(v, invariant(players["tie"], v, Random(74200 + turn))) == expected


def test_stratum_without_wins_cannot_spend_new_two_turn_losses(players):
    v = example(74)
    samples = raid.draw(players["base"].search, v, raid.TAGS[1])
    ms = [(7, 8), (7, 2)]
    (f,) = [f for f in (1, 3) if Defence(v).guard.known.get(f) == {12}]
    trial = raid.assess(v, samples, ms, f)
    assert trial.safe == (True, True) and trial.losses == (0, 25)
    assert raid.shortlist(trial) == 1
    assert not raid.supported(v, samples, ms, f, 0.25)


def test_weighting_applies_to_short_wins_too(players):
    v = example(120)
    samples = raid.draw(players["base"].search, v, raid.TAGS[1])
    ms = [(7, 11), (7, 6)]
    assert raid.supported(v, samples, ms, 1, 0.0)
    # Stress an unsupported stratum, regardless of the fitted chance.
    assert not raid.supported(v, samples, ms, 1, 0.5)
