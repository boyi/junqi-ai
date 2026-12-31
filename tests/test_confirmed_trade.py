"""Only the own setup and public events are needed to decide on a trade."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search import counter
from junqi.search.confirmed_trade import Defence, decide, trade
from scripts.recall_trial import verify

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


def case(n):
    data = json.loads(Path(__file__).with_name("trade_views.json").read_text())[str(n)]
    return reconstruct(data["own"], 0, data["events"][0][0], data["events"]), tuple(
        data["old"]
    )


@pytest.mark.parametrize(
    "n,ranks,move",
    [(174, {9}, (39, 44)), (153, {8, 9}, (38, 44)), (173, {4, 5, 6, 7, 8}, None)],
)
def test_public_bounds_on_the_surviving_attacker(n, ranks, move):
    v, old = case(n)
    assert Defence(v).guard.known[44] == ranks
    assert trade(v, old) == move


def test_reject_hidden_ranks_and_illegal_proposal():
    v, old = case(174)
    board = list(v.board)
    board[44] = -9
    with pytest.raises(ValueError, match="unmasked"):
        trade(replace(v, board=tuple(board)), old)
    with pytest.raises(ValueError, match="illegal"):
        trade(v, (2, 58))
    assert trade(v, (39, 44)) is None


def test_preserve_defence_and_require_three_turn_hold(monkeypatch):
    v, old = case(174)

    def cannot_hold(self, moves, depth, strict):
        assert moves == [(39, 44)] and depth == 3 and strict
        return set()

    monkeypatch.setattr(Defence, "check", cannot_hold)
    assert trade(v, old) is None


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
@pytest.mark.parametrize("n", [153, 174])
def test_same_action_on_rotated_and_resampled_positions(n):
    v, old = case(n)
    policy = partial(decide, load_actor(BASE))
    ref, action = policy(v, counter.EMPTY)
    assert ref.kind == "base" and ref.move == old
    assert action.kind == "trade" and action.move == trade(v, old)
    verify(v, counter.EMPTY, (ref, action), policy=policy)


@pytest.mark.parametrize("remaining,kind", [(2, "base"), (0, "intercept")])
def test_never_override_an_active_defence(monkeypatch, remaining, kind):
    from junqi.search import confirmed_trade

    v, old = case(174)
    state = counter.State(remaining)
    ref = counter.Turn(old, state, kind)
    monkeypatch.setattr(
        confirmed_trade.recall, "decide", lambda *args: (ref, ref, None)
    )
    monkeypatch.setattr(
        confirmed_trade, "trade", lambda *args: pytest.fail("overrode defence")
    )
    assert decide(None, v, state) == (ref, ref)
