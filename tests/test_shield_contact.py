"""Decision boundaries for an uncertain exchange and a forced recapture."""

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.search import counter
from junqi.search import shield_contact as policy
from tests.test_contact_risk import BASE, approach, load_actor


def bait():
    own = [0] * 30 + [
        7,
        7,
        3,
        3,
        9,
        2,
        0,
        1,
        0,
        1,
        6,
        10,
        0,
        10,
        5,
        2,
        0,
        5,
        0,
        8,
        1,
        3,
        11,
        4,
        11,
        4,
        2,
        6,
        12,
        11,
    ]
    moves = [
        (1, 29, 34, 2),
        (0, 34, 38, 0),
        (1, 16, 21, 0),
        (0, 47, 46, 0),
        (1, 24, 34, 0),
    ]
    return reconstruct(own, 0, 1, [[*e, -1, -1] for e in moves])


def test_cannot_interfere_with_pending_interception():
    replies = (counter.Reply((0, 1, 2), (1, 2, 3), (2, 3)),)
    assert (
        policy.change(None, (), bait(), (38, 34), counter.State(replies=replies))
        is None
    )
    with pytest.raises(ValueError, match="illegal"):
        policy.change(None, (), bait(), (0, 59))


def test_only_an_immediate_lower_cost_exchange(monkeypatch):
    v = bait()

    def pick(risk):
        monkeypatch.setattr(policy, "features", lambda *_: ([0.0, risk], None))
        return policy.change(None, (), v, (38, 34))

    assert pick(0.7999) is None
    assert pick(0.8) == policy.Challenge((33, 34), 0.8, "contact")
    assert not policy.screens(v.board, (38, 34), (33, 34))


def test_cheap_shield_preserves_required_horizon(monkeypatch):
    v = approach(51)
    state = counter.State(2)
    assert list(policy.alternatives(v, (53, 51))) == [(48, 52)]
    monkeypatch.setattr(policy, "features", lambda *_: ([0.0, 0.0], None))
    assert policy.change(None, (), v, (53, 51), state).reason == "last"
    monkeypatch.setattr(policy, "prove", lambda *args: False)
    assert policy.change(None, (), v, (53, 51), state) is None


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_protect_last_commander_unless_the_move_is_forced():
    torch.set_num_threads(1)
    actor = load_actor(BASE)
    for j in (51, 52):
        v = approach(j)
        ref, q, pick = policy.decide(actor, (), v, counter.State(2))
        assert ref.move == (53, j)
        assert q.state == ref.state == counter.State(1)
        if j == 51:
            assert q.move == (48, 52) and pick.reason == "last"
        else:
            assert q == ref and pick is None
