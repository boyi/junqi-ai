"""Only the friendly setup and public events are stored for these machine games."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge188
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import second_runner as runner
from junqi.search.advance140 import State
from scripts.branch_audit import unchanged

CASES = json.loads(Path(__file__).with_name("second_runner.json").read_text())


def frame(case):
    return reconstruct(case["own"], 0, case["first"], case["events"])


def test_miss_deduces_other_hq_only_on_next_turn():
    for case in CASES:
        v = frame(case)
        assert v.board[3] == -13
        assert runner.target(v) == 3
        assert (
            runner.target(
                reconstruct(case["own"], 0, case["first"], case["events"][:-2])
            )
            is None
        )
        assert runner.target(replace(v, history=v.history + v.history[-2:])) is None
        bad = list(v.board)
        bad[3] = -5
        with pytest.raises(ValueError, match="unmasked"):
            runner.proposal(None, replace(v, board=tuple(bad)), tuple(case["move"]))


def test_conservative_sample_rule():
    flat = [(0.5, 0.5)] * 8
    assert not runner.accept(flat)
    assert runner.accept(flat[:7] + [(0, 1)])
    assert not runner.accept(flat[:6] + [(1, 0.5), (0, 1)])
    assert not runner.accept([(0, 1)] * 7)


def test_do_not_interrupt_players():
    for before, after in ((State(early=True), State()), (None, State(warned=True))):
        stub = SimpleNamespace(actor=None, step=lambda *_, s=after: ((33, 7), s))
        assert runner.Player(stub).step(None, 0, 0, None, before) == ((33, 7), after)


@pytest.fixture(scope="module")
def player():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge188.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return runner.Player(challenge188.load(root)[1].player)


@pytest.mark.parametrize(
    "case,new,length", zip(CASES, [(41, 40), (33, 8)], [3, 1], strict=True)
)
def test_actual_policy_across_armies_and_seats(case, new, length, player):
    v = frame(case)
    old = tuple(case["move"])
    route = runner.proposal(player.actor, v, old)
    assert route.move == new and route.remaining == length < route.before
    armies = list(draws(v, 2, 18903))
    assert armies[0] != armies[1]
    for b in armies:
        assert private_setup(b, 0) == case["own"]
        for args in unchanged(v, b, case["first"], case["events"]):
            m, post = player.base.step(*args, None)
            assert rotate(m, args[1]) == old and post == State()
            move, after = player.step(*args, None)
            assert rotate(move, args[1]) == new and after == post
            conservative = runner.Player(player.base, hold_home=True)
            m2, post2 = conservative.step(*args, None)
            expected = old if new == (41, 40) else new
            assert rotate(m2, args[1]) == expected and post2 == post


def test_guard_in_camp_can_remove_both_engineer_landings():
    v = frame(CASES[1])
    assert v.board[33] == 1 and v.board[13] == -13
    assert runner.certain_takers(v, (33, 7)) == {13}
    assert runner.certain_takers(v, (33, 8)) == {13}
    with pytest.raises(ValueError, match="draw"):
        runner.certain_takers(replace(v, quiet=69), (33, 8))
    assert not runner.certain_takers(frame(CASES[0]), (41, 40))


def test_follow_runner_by_identity_after_capture_trade_and_replacement():
    from scripts.second_runner_report import delivered

    approach = [(0, 33, 8, 0)]
    assert delivered(approach + [(1, 13, 8, 2), (0, 8, 3, 4)])
    assert not delivered(
        approach + [(1, 13, 8, 3), (0, 6, 8, 0), (1, 9, 14, 0), (0, 8, 3, 4)]
    )
    assert not delivered(
        approach + [(1, 13, 8, 1), (0, 6, 8, 1), (1, 9, 14, 0), (0, 8, 3, 4)]
    )
    assert not delivered(approach + [(1, 9, 14, 0), (0, 2, 3, 4)])


@pytest.mark.parametrize(
    "dst,outcome,active",
    [(29, 0, False), (30, 1, True), (44, 0, True), (53, 2, False), (51, 3, False)],
)
def test_only_the_surviving_reply_in_our_half_counts(dst, outcome, active):
    v = SimpleNamespace(history=[(1, 26, dst, outcome, 0, -1, -1)])
    assert runner.home_reply(v) is active
