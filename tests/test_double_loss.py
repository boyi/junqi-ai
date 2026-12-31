"""Protect the second senior defender after a failed recapture on a rail."""

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search import bomb_plan, counter, double_loss
from scripts.recall_trial import verify


def case():
    z = json.loads(Path(__file__).with_name("sequence_views.json").read_text())["87"]
    return reconstruct(z["own"], 0, z["events"][0][0], z["events"]), tuple(z["old"])


@pytest.mark.parametrize(
    "rank,reserve,expected",
    [
        (7, 0, ()),
        (8, 0, (50,)),
        (9, 8, (50,)),
        (8, 8, ()),
        (9, 10, ()),
        (10, 0, ()),
    ],
)
def test_rail_is_opened_only_after_our_attacker_is_lost(rank, reserve, expected):
    b = [0] * 60
    b[40], b[45], b[50], b[51] = -13, 7, 7, reserve
    v = SimpleNamespace(board=tuple(b))
    assert double_loss.follow(v, (45, 40), rank) == expected


def test_intervention_cannot_cancel_a_response_or_act_twice(monkeypatch):
    v, old = case()
    monkeypatch.setattr(
        double_loss, "assess", lambda *args: pytest.fail("cancelled a plan")
    )
    for state, kind in [
        (bomb_plan.State(used=True), "base"),
        (bomb_plan.EMPTY, "recall"),
        (bomb_plan.State(counter.State(1)), "base"),
    ]:
        ref = counter.Turn(old, state.defence, kind)
        monkeypatch.setattr(
            double_loss.recall, "decide", lambda *args, ref=ref: (old, ref, None)
        )
        assert double_loss.decide(None, v, state) == (ref, old, state, None)


@pytest.mark.parametrize("strict", [False, True])
def test_87_prevents_both_senior_losses_in_either_seat(strict):
    path = Path(__file__).parents[1] / "experiments" / "061.pt"
    if not path.exists():
        pytest.skip("requires 061")
    v, old = case()
    policy = partial(double_loss.decide, load_actor(path), strict=strict)
    result = policy(v)
    ref, move, state, alert = result
    assert old == ref.move == (49, 44)
    assert v.board[49] == v.board[54] == 7
    assert alert.second == ((8, 54), (9, 54))
    assert alert.margin > 0
    assert state.used and move == (38, 44) and v.board[38] == 10
    verify(v, bomb_plan.EMPTY, result, policy=policy)


def test_108_avoid_paying_for_a_speculative_second_loss():
    path = Path(__file__).parents[1] / "experiments" / "061.pt"
    if not path.exists():
        pytest.skip("requires 061")
    z = json.loads(Path(__file__).with_name("double_view.json").read_text())
    assert min(z["own"]) == 0
    v = reconstruct(z["own"], 0, z["events"][0][0], z["events"])
    actor = load_actor(path)
    for strict in (False, True):
        policy = partial(double_loss.decide, actor, strict=strict)
        result = policy(v)
        ref, move, state, alert = result
        assert ref.move == tuple(z["old"]) == (36, 30)
        assert v.board[30] == -13
        if strict:
            assert move == ref.move and state == bomb_plan.EMPTY and alert is None
        else:
            assert state.used and alert.margin > 0
            assert move == (40, 30) and v.board[move[0]] == 10
        verify(v, bomb_plan.EMPTY, result, policy=policy)
