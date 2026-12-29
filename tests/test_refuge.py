"""Regression cases for the last mobile piece, using one player's transcript."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import rotate
from junqi.search import refuge
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Search, Simulation
from scripts import refuge_pairs
from scripts.pursuit_pairs import load
from scripts.refuge_audit import exits, losses, position, public_conflicts
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

DIR = Path(__file__).parents[1] / "experiments"


def at(turn):
    row = json.loads(Path(__file__).with_name("refuge_case.json").read_text())
    assert set(row) == {"own", "events", "first"}
    d, m = Defence(observe(row)).past((188 - turn) // 2)
    assert len(d.v.history) + 1 == turn
    return d.v, m


def army(v, fixed):
    ev = Evidence(v.history)
    ranks = Sampler(ev, [[1.0] * 12 for _ in ORIGINS]).draw(
        Random(724), fixed={ev.at[i]: r for i, r in fixed.items()}
    )
    board = opening(v)
    for t, rank in ranks.items():
        board[t] = -rank
    full = position(v, board)
    return board, [1 << -x if x < 0 else 0 for x in full]


def twins(v, src):
    original, mask = army(v, {9: 3, 17: 6, src: 9, 48: 3})
    swapped = original.copy()
    cells = Evidence(v.history).at
    i, j = cells[9], cells[17]
    swapped[i], swapped[j] = swapped[j], swapped[i]
    full = position(v, swapped)
    other = [1 << -x if x < 0 else 0 for x in full]
    assert [k for k in range(60) if mask[k] != other[k]] == [9, 17]
    return [(original, mask), (swapped, other)]


def test_two_individual_escapes_do_not_make_one_public_defence():
    v, m = at(138)
    boards, masks = zip(*twins(v, 33), strict=True)
    choices = []
    for board in boards:
        assert not losses(position(v, board), v.quiet, m)
        event, replies = exits(v, board, m, (33, 30))
        assert event == (1, 33, 30, 0, -1, -1)
        choices.append(replies)
        sim = Simulation(board, v.history)
        sim.move(m)
        sim.move(rotate((33, 30), 1))
        assert sim.decision() == at(140)[0]
    assert choices == [{(11, 7)}, {(11, 12), (11, 16)}]
    assert refuge.failures(v, [m], masks, 2) == [set()]
    assert not refuge.common_cover(v, m, masks, set())
    lost, clashes = public_conflicts(v, boards, m)
    assert not lost and any(x[1] == event for x in clashes)
    for board in boards:
        assert public_conflicts(v, [board], m) == (set(), [])


def test_going_back_can_be_the_only_exit():
    v, m = at(140)
    assert m == (11, 7) and v.quiet == 67
    boards, masks = zip(*twins(v, 30), strict=True)
    moves = [m, (11, 12), (11, 16)]
    for depth in (1, 2):
        actual = refuge.failures(v, moves, masks, depth)
        assert actual == [{1}, {0}, {0}]
        for i, b in enumerate(boards):
            y = position(v, b)
            for bad, x in zip(actual, moves, strict=True):
                assert bool(losses(y, v.quiet, x, depth)) == (i in bad)


@pytest.mark.parametrize(
    ("turn", "fixed", "reply", "escape"),
    [
        (126, {9: 3, 17: 6, 25: 9, 48: 3, 6: 11}, (17, 13), (13, 14)),
        (186, {6: 11, 19: 9, 11: 6, 42: 3}, (19, 13), (13, 17)),
    ],
)
def test_quiet_remote_camp_entry_can_force_loss(turn, fixed, reply, escape):
    v, m = at(turn)
    b, mask = army(v, fixed)
    y = position(v, b)
    assert not losses(y, v.quiet, m, 1)
    assert losses(y, v.quiet, m, 2) == [reply]
    assert not losses(y, v.quiet, escape, 2)
    assert not exits(v, b, m, reply)[1]
    assert exits(v, b, escape, reply)[1]
    assert refuge.failures(v, [m, escape], [mask], 1) == [set(), set()]
    assert refuge.failures(v, [m, escape], [mask], 2) == [{0}, set()]
    assert public_conflicts(v, [b], m) == ({0}, [])
    assert public_conflicts(v, [b], escape) == (set(), [])
    assert refuge.common_cover(v, escape, [mask], set())
    assert not refuge.common_cover(v, m, [mask], {0})


def test_draw_clock_changes_the_same_two_turn_trap():
    v, m = at(186)
    board, mask = army(v, {6: 11, 19: 9, 11: 6, 42: 3})
    y = position(v, board)
    for quiet, lost in ((66, True), (67, False), (68, False), (69, False)):
        assert bool(losses(y, quiet, m, 2)) is lost
        assert bool(refuge.failures(replace(v, quiet=quiet), [m], [mask], 2)[0]) is lost


def test_protect_immediate_draw_attacks_and_uncontested_moves():
    v, m = at(186)
    assert not refuge.eligible(replace(v, quiet=69), m)
    assert not refuge.eligible(replace(v, actions=(m,)), m)
    assert not refuge.eligible(v, (13, 19))
    assert refuge.eligible(v, m)
    assert (13, 17) in refuge.alternatives(v, m)
    assert not refuge.eligible(replace(v, board=(4,) + v.board[1:]), m)


def test_sampling_failure_preserves_the_original_probabilities(monkeypatch):
    v, m = at(186)

    def fail(*args):
        raise ArithmeticError

    monkeypatch.setattr(refuge, "armies", fail)
    result = [float(x == m) for x in v.actions]
    result[0] += 0.001
    assert (
        refuge.reconsider(type("T", (), {"refuge": "common"}), v, result, result)
        is result
    )


@pytest.mark.parametrize("mode", ["common", "immediate", "separate"])
def test_no_new_immediate_loss_even_if_average_improves(monkeypatch, mode):
    v, m = at(186)
    monkeypatch.setattr(refuge, "armies", lambda *_: [])
    monkeypatch.setattr(refuge, "alternatives", lambda *_: [(13, 17)])
    monkeypatch.setattr(
        refuge,
        "failures",
        lambda *args: (
            [set(range(1, 32)), {0}] if args[-1] == 1 else [set(range(32)), {0}]
        ),
    )
    info = refuge.evaluate(None, v, m, [], mode)
    assert info["selected"] == 0


@pytest.fixture(scope="module")
def models():
    folder = DIR / "models"
    if not (DIR / "061.pt").exists() or not all(
        (folder / (name + ".pt")).exists() for name in refuge_pairs.VERSIONS.values()
    ):
        pytest.skip("requires frozen 072 weights")
    refuge_pairs.setup(DIR / "061.pt", folder)
    return refuge_pairs.players


def test_cannot_enable_with_another_rescorer(models):
    raw = load(DIR / "061.pt")
    for spec in (
        {"refuge072": None},
        {"refuge072": "mixed"},
        {"refuge072": "common", "shelter071": {"mode": "risk"}},
    ):
        with pytest.raises(ValueError, match="refuge requires"):
            Search({**raw, **spec})


@pytest.mark.parametrize(
    ("turn", "answer"),
    [(126, (13, 14)), (138, (7, 11)), (140, (11, 7)), (186, (13, 17))],
)
def test_independent_counterfactuals_use_the_same_visible_input(models, turn, answer):
    v, original = at(turn)
    for name, actor in models.items():
        dist = invariant(actor, v, Random(72000 + turn))
        assert best(v, dist) == (original if name in ("base", "immediate") else answer)
        if turn in (138, 140):
            for b, _ in twins(v, 33 if turn == 138 else 30):
                assert probabilities(actor, Simulation(b, v.history).decision()) == dist
        if name != "base":
            plan = refuge.evaluate(
                actor.search, v, original, neural_prior(actor, v), name
            )
            assert plan["moves"][plan["selected"]] == best(v, dist)


def test_interception_must_precede_loss_of_the_second_engineer():
    row = json.loads(Path(__file__).with_name("refuge_flag.json").read_text())
    assert set(row) == {"own", "events", "first"}
    late = observe(row)
    early, attack = Defence(late).past(1)
    block = (46, 52)
    assert len(late.history) == 60 and len(late.actions) == 7
    assert attack == (11, 6) and not refuge.eligible(early.v, attack)
    assert early.check(early.v.actions, 2, True) == {block}
    assert not Defence(late).check(late.actions, 2, True)
    # Construct one legal witness. Holding the same public transcript fixed,
    # even a defender who could see the opposing ranks would now be too late.
    b, mask = army(late, {53: 7, 5: 2})
    board = position(late, b)
    assert all(losses(board, late.quiet, m, 2) for m in late.actions)
    assert refuge.failures(late, late.actions, [mask], 2) == [{0}] * 7
    before = position(early.v, b)
    assert not losses(before, early.v.quiet, block, 2)
    assert (53, 52) in losses(board, late.quiet, block, 1)
