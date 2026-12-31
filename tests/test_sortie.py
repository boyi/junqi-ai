"""Regression positions contain only the player's half and public events."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models import exposure
from junqi.models.policy import load_actor
from junqi.search import sortie
from junqi.search import sortie_follow as follow
from junqi.search.rescue import Defence
from scripts.exposure_rows import labels
from scripts.recall_trial import verify
from scripts.sortie_audit import casualties


def case(n, after=False):
    row = json.loads(Path(__file__).with_name("sortie_views.json").read_text())[str(n)]
    h = row["events"] + (row["reply"] if after else [])
    return reconstruct([0] * 30 + row["own"], 0, h[0][0], h), tuple(row["move"])


@pytest.fixture(scope="module")
def actor():
    path = Path(__file__).parents[1] / "experiments" / "061.pt"
    if not path.exists():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    return load_actor(path)


class Forecast(torch.nn.Module):
    def forward(self, x):
        # Use only the largest raw threat to exercise the decision logic.
        return torch.stack(
            [x[:, 0].clamp(0.001, 0.999).logit(), torch.full_like(x[:, 0], -0.5)], 1
        )


@pytest.mark.parametrize("n", [147, 19])
def test_follow_tracks_capturer_and_changes_only_when_still_exposed(actor, n):
    policy = partial(follow.decide, actor, [Forecast()])
    v, m = case(n)
    ref, move, state, pick = result = policy(v, follow.EMPTY)
    assert ref.move == m and pick.reason == "wait" and state.officer == m[0]
    verify(v, follow.EMPTY, result, policy=policy)
    u, _ = case(n, True)
    assert tuple(u.history[-2][1:3]) == move
    ref, move, nxt, pick = result = policy(u, state)
    assert ref.move == m and not nxt.threats and nxt.plan.used
    verify(u, state, result, policy=policy)
    if n == 147:
        assert move == m and not pick
        assert 29 in state.threats and 29 not in follow.threats(
            u, m, Defence(u).guard.known
        )
    else:
        d = Defence(u)
        assert not d.check(u.actions, 3, True)
        assert move == (38, 32) and move in d.check([move], 2, True)
        assert not d.check([move], 3, False)
        assert follow.protect(actor, [Forecast()], u, m, (-1,)) is None
        assert policy(u, nxt)[1] == m


def test_features_and_search_ignore_real_army(actor):
    v, m = case(147)

    def policy(u, old):
        return exposure.encode(actor, u, old), sortie.consider(
            actor, u, old, [Forecast()], sortie.MODES
        )

    x, decisions = result = policy(v, m)
    assert len(x) == exposure.WIDTH and "horizon" in decisions
    verify(v, m, result, policy=policy)


def test_reject_leaked_ranks():
    v, m = case(147)
    b = list(v.board)
    b[49] = -9
    u = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        exposure.encode(None, u, m)
    with pytest.raises(ValueError, match="unmasked"):
        follow.decide(None, None, u)


def test_rail_reopens_after_attacker_moves():
    b = [0] * 60
    b[38], b[49] = 8, -13
    assert dict(exposure.paths(b, (38, 34)))[49] == 8
    b[54] = 10
    assert dict(exposure.paths(b, (38, 34)))[49] == 10
    b[39] = 1
    assert 49 not in dict(exposure.paths(b, (38, 34)))


def test_loss_is_offset_only_by_actual_recapture():
    b = [0] * 60
    b[38], b[49], b[54] = 8, -9, 10
    events = [[0, 38, 34, 0], [1, 49, 34, 1], [0, 54, 34, 3]]
    cost = list(range(12))
    assert labels(b, events, 2, cost, horizon=1) == (0, -8)
    assert labels(b, events, 2, cost) == (0, -9)
    assert labels(b, events[:2], 1, cost) == (1, -9.5)
    assert labels(b, tuple(map(tuple, events[:2])), 1, cost) == (1, -9.5)
    assert casualties(b, events, 38) == (1, 1)


def test_reuse_of_square_does_not_lose_another_officer_twice():
    b = [0] * 60
    b[38], b[49], b[54] = 8, -9, 7
    events = [[0, 38, 34, 0], [1, 49, 34, 1], [0, 54, 34, 2]]
    assert casualties(b, events, 38) == (1, 2)
