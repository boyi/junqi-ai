"""Timing decisions must be invariant to replacing the opponent's setup."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models import bomb_value as value
from junqi.models.policy import load_actor
from junqi.models.reply_graph import Response, inputs, tracks
from junqi.search import bomb_plan as plan
from junqi.search import counter
from junqi.search.bomb_choice import Pair, offer, target
from scripts.bomb_trial import available
from scripts.recall_trial import verify

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


@pytest.fixture(scope="module")
def actor():
    if not BASE.exists():
        pytest.skip("requires 061")
    torch.set_num_threads(1)
    return load_actor(BASE)


def case(n):
    r = json.loads(Path(__file__).with_name("bomb_decisions.json").read_text())[str(n)]
    return reconstruct(r["own"], 0, r["events"][0][0], r["events"]), tuple(r["old"])


def fixed(gap):
    w = torch.zeros((2, len(value.COLUMNS) + 1), dtype=torch.float64)
    w[:, 0] = gap
    return {"conditioned": w, "public": w.clone()}


def test_distinguish_relocating_a_bomb_from_spending_it(actor):
    v, old = case(31)
    assert old == (19, 13) and v.board[19] == 10 and v.board[13] == 0
    p = offer(actor, v, old)
    assert p == Pair((45, 40), old)
    assert target(v, old) == 40
    assert value.panel(actor, v, p, old)
    with pytest.raises(ValueError, match="two legal"):
        value.panel(actor, v, Pair(p.bomb, p.bomb), p.bomb)


@pytest.mark.parametrize(
    "n,old,other,unsafe",
    [
        (60, (47, 46), (45, 40), False),
        (84, (38, 32), (17, 11), True),
        (133, (39, 29), (40, 36), False),
    ],
)
def test_quiet_escape_and_follow_up_checks(actor, n, old, other, unsafe):
    v, m = case(n)
    assert m == old
    p = offer(actor, v, m)
    assert set(p) == {old, other}
    assert plan.exposed(v, p) is unsafe
    x = value.panel(actor, v, p, m)
    scores = fixed(-0.25 if m == p.bomb else 0.25)
    pick = plan.choice(v, m, p, x, scores, "conditioned")
    if unsafe:
        assert pick is None
    else:
        assert pick.move == other


def test_unknown_piece_cannot_be_replaced_with_its_true_rank(actor):
    v, m = case(84)
    p = offer(actor, v, m)
    b = list(v.board)
    b[m[1]] = -9
    u = replace(v, board=tuple(b))
    for f in (
        lambda: offer(actor, u, m),
        lambda: tracks(u),
        lambda: value.panel(actor, u, p, m),
        lambda: plan.decide(actor, fixed(0), u),
    ):
        with pytest.raises(ValueError, match="unmasked"):
            f()
    with pytest.raises(ValueError, match="illegal"):
        offer(actor, v, (3, 56))


def test_both_players_encoder_views_and_resampled_prefixes(actor):
    v, m = case(60)
    pair = offer(actor, v, m)

    def policy(view, _):
        batch = inputs(actor.search.replies, [view])
        return (
            value.panel(actor, view, pair, m),
            batch.track.tolist(),
            batch.baseline.tolist(),
        )

    expected = policy(v, None)
    verify(v, None, expected, policy=policy)
    # The flag was revealed on ply two. The commander is already gone.
    assert v.history[1][-1] == 3 and v.board[3] == -12
    assert expected[0].ranks == (6, 7, 8)


def test_missing_rank_worlds_cannot_trigger_change(actor, monkeypatch):
    v, m = case(60)
    monkeypatch.setattr(value, "hypotheses", lambda *args: [])
    assert not plan.consider(actor, v, m, fixed(0.9), plan.MODES[:3])
    monkeypatch.setattr(value, "hypotheses", lambda *args: [[0] * 60])
    with pytest.raises(ValueError, match="incomplete"):
        plan.consider(actor, v, m, fixed(0.9), ["conditioned"])


def test_no_changes_during_defence_or_after_use(monkeypatch):
    v, m = case(60)
    monkeypatch.setattr(
        plan, "consider", lambda *args: pytest.fail("unexpected override")
    )
    for state, kind in [
        (plan.State(counter.State(2)), "base"),
        (plan.EMPTY, "siege"),
        (plan.State(used=True), "base"),
    ]:
        ref = counter.Turn(m, counter.EMPTY, kind)
        monkeypatch.setattr(
            plan.recall, "decide", lambda *args, ref=ref: (m, ref, None)
        )
        q, move, nxt, pick = plan.decide(None, {}, v, state)
        assert (
            q == ref
            and move == m
            and nxt == plan.State(used=state.used)
            and pick is None
        )
    assert not available({6: {"state": [0, ["pending"]]}}, 8)
    assert not available({6: {"state": [2, []]}}, 8)
    assert not available({8: {}}, 8)
    assert available({6: {"state": [0, []]}}, 8)


def test_one_intervention_then_baseline(actor):
    v, m = case(60)
    policy = lambda u, s: plan.decide(actor, fixed(0.6), u, s)
    result = policy(v, plan.EMPTY)
    ref, move, state, pick = result
    assert ref.move == m and move == (45, 40) and state.used and pick.reason == "spend"
    verify(v, plan.EMPTY, result, policy=policy)
    assert policy(v, state)[1] == m


def test_uncertainty_and_threshold_veto(actor):
    v, m = case(60)
    pair = offer(actor, v, m)
    x = value.panel(actor, v, pair, m)
    assert plan.choice(v, m, pair, x, fixed(plan.MARGIN), "conditioned") is None
    w = fixed(0.24)
    w["conditioned"][:, 0] = torch.tensor([-0.2, 0.7])
    assert plan.choice(v, m, pair, x, w, "conditioned") is None


def test_graph_mask_and_initializer(actor):
    batch = inputs(actor.search.replies, [case(60)[0], case(84)[0]])
    result = Response()(batch)
    torch.testing.assert_close(result, batch.baseline)
    assert (torch.isfinite(result).sum(1) > 0).all()
    assert batch.track.shape == (2, 60, 16)
    assert (batch.track[:, :, 8:10].sum(1) > 0).all()


def test_response_panel_after_side_swap_and_hidden_replacement(actor):
    v, _ = case(60)
    model = Response().eval()
    weights = {**fixed(0.8), "response": model, "graph": fixed(0.8)["conditioned"]}

    def policy(u, state):
        return plan.decide(actor, weights, u, state, mode="graph")

    result = policy(v, plan.EMPTY)
    assert result[1] == (45, 40) and result[-1].reason == "spend"
    verify(v, plan.EMPTY, result, policy=policy)
