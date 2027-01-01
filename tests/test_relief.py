"""Public-prefix counterplay, paired returns, and controller state."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models import relief as model
from junqi.models import rival
from junqi.search import relief as policy
from junqi.search.guard import after
from scripts import partition_check as ck
from scripts import relief_fit as fit
from scripts import relief_worlds as worlds
from scripts.relief_compare import error_interval
from scripts.rival_follow import captures

CASE = Path(__file__).with_name("rival147.json")
BOMB = (38, 34)
RESCUE = (14, 13)


def test_error_resampling_keeps_correlated_seats_and_skips_empty_draws():
    # Each occupied block has the same mean, with different decision counts.
    ids = np.array([0, 1, 4])
    delta = np.array([-0.1, 0.5, 0.2])
    np.testing.assert_allclose(error_interval(ids, delta, 4, 12), [0.2, 0.2])
    with pytest.raises(ValueError):
        error_interval(ids, delta, 4, 10)


def case(name="145", seat=0):
    r = json.loads(CASE.read_text())[name]
    own = [0] * 30 + r["own"]
    h = r["events"]
    return (
        own[::-1] if seat else own,
        seat,
        r["first"] ^ seat,
        list(map(reverse, h)) if seat else h,
    )


@pytest.mark.parametrize("name", ["80", "115"])
def test_fresh_threats_do_not_depend_on_the_real_attacker_or_seat(name):
    row = json.loads(CASE.with_name("relief148.json").read_text())[name]
    assert set(row) == {"own", "first", "events"}
    assert len(row["own"]) == 30 and all(r >= 0 for r in row["own"])
    own = [0] * 30 + row["own"]
    h, f = row["events"], row["first"]
    v = reconstruct(own, 0, f, h)
    assert v == reconstruct(own[::-1], 1, 1 - f, [reverse(e) for e in h])
    old = worlds.FRESH[name]
    if name == "115":
        # Both C1 and E2 can take the division commander without a sure reply.
        assert v.board[45] == 7 and len(h) == 12
        assert captures(v, old) == {(10, 15, 1): False, (21, 15, 1): False}
        expected = {(10, 15, 8), (10, 15, 9), (21, 15, 8), (21, 15, 9), (21, 15, 10)}
        retreat = (45, 46)
    else:
        # E1 might be a bomb, but no higher officer can take the commander.
        assert v.board[30] == 9 and len(h) == 9
        assert not captures(v, old)
        expected = {(20, 30, 10)}
        retreat = (30, 36)
    assert policy.guard.threats(v, old) == expected
    assert not policy.guard.threats(v, retreat)


def test_rail_only_opens_when_the_right_attacker_leaves():
    v = reconstruct(*case())
    b = after(list(v.board), *BOMB)
    known = ck.position(v).known
    assert b[34] == 10 and b[14] == 7
    assert model.counters(b, 29, 14, known) == {34}
    assert model.counters(b, 9, 14, known) == set()
    assert captures(v, BOMB)[29, 14, 1] and not captures(v, BOMB)[9, 14, 1]
    # If an ordinary officer replaces the bomb, it must cover the largest possible rank.
    b[34] = 8
    assert model.counters(b, 29, 14, {29: {8, 9}}) == set()
    assert model.counters(b, 29, 14, {29: {8}}) == {34}
    assert model.counters(b, 29, 14, {29: {7, 10}}) is None


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        (None, 0),
        ([1, 29, 49, 1], 0),
        ([1, 29, 14, 2], 0),
        ([1, 9, 14, 3], 1),
        ([1, 9, 14, 1], 2),
        ([1, 29, 14, 1], 3),
    ],
)
def test_category_only_uses_the_public_reply(reply, label):
    assert model.event({29: True, 9: False}, 14, reply) == label


class Prior:
    def distribution(self, *_):
        return torch.full((25, 12), 1 / 12)


@pytest.mark.parametrize(
    ("name", "move", "save", "target"),
    [("145", BOMB, RESCUE, 14), ("142", (47, 46), (45, 46), 45)],
)
def test_counter_probabilities_and_seat_invariance(
    name, move, save, target, monkeypatch
):
    actor = SimpleNamespace(search=Prior())
    net = rival.Rival("basic")
    monkeypatch.setattr(
        model, "neural_prior", lambda a, v: [1 / len(v.actions)] * len(v.actions)
    )
    args = case(name)
    v = reconstruct(*args)
    before = policy.guard.risks(actor, net, v, move)[target]
    q = policy.guard.Save(save, target, before, 0, 3)
    x, book = model.encode(actor, net, v, move, q)
    assert (x, book) == model.encode(actor, net, reconstruct(*case(name, 1)), move, q)
    assert sum(x[-4:]) == pytest.approx(1)
    assert book == {i: ok for (i, j, _), ok in captures(v, move).items() if j == target}
    assert x[-1] > 0 if name == "145" else x[-1] == 0
    assert x[12] >= x[-1] - 1e-6


def test_uncovered_subtracts_only_guaranteed_replies():
    x = torch.zeros(3, model.WIDTH)
    x[:, 12] = torch.tensor([0.598, 0.481, 0.41])
    x[:, -1] = torch.tensor([0.585, 0.0, 0.382])
    assert policy.uncovered(x).tolist() == [False, True, False]


def test_proposal_rejects_new_counterthreat(monkeypatch):
    v = reconstruct(*case("108"))
    old = (28, 23)
    q = policy.guard.Save((44, 38), 44, 0.77, 0.007, 3)
    monkeypatch.setattr(policy.guard, "propose", lambda *args, **kw: q)
    assert policy.offer(None, None, v, old) is None


@pytest.mark.parametrize("mode", model.MODES)
def test_prediction_marginalizes_before_seeing_event(mode):
    net = model.Returns(mode)
    x = torch.zeros((3, model.WIDTH))
    x[:, -4:] = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.25, 0.0, 0.25, 0.5], [0.0, 1.0, 0.0, 0.0]]
    )
    scores, values, logits = net(x)
    if mode == "conditional":
        probs = logits.softmax(1)
        assert torch.equal(probs == 0, x[:, -4:] == 0)
        torch.testing.assert_close(scores, (probs[:, :, None] * values).sum(1))
        torch.testing.assert_close(scores[0], values[0, 0])
    else:
        torch.testing.assert_close(scores, values[:, 0])
    if mode == "direct":
        torch.testing.assert_close(scores[0], scores[1])
    loss = fit.objective(
        net,
        x,
        torch.tensor([[0.0, 1.0], [0.5, 1.0], [1.0, 0.0]]),
        torch.tensor([0, 3, 1]),
    )
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("seat", [0, 1])
def test_controller_decline_and_pending_both_use_up_the_offer(monkeypatch, seat):
    play = policy.guard.play
    args = case(seat=seat)

    class Base:
        actor = None
        post = play.State()

        def step(self, *args):
            return rotate(BOMB, seat), self.post

    base = Base()
    monkeypatch.setattr(
        policy, "offer", lambda *_: policy.guard.Save(RESCUE, 14, 0.59, 0.03, 3)
    )
    for accept in (True, False):
        player = policy.Player(base, None, lambda *_, accept=accept: accept)
        a, s = player.step(*args)
        assert rotate(a, seat) == (RESCUE if accept else BOMB) and s.considered
        assert player.step(*args, s) == (rotate(BOMB, seat), s)
    base.post = play.State(warned=True)
    a, s = player.step(*args)
    assert rotate(a, seat) == BOMB and s == play.Pending(base.post, True)
    base.post = play.State()
    a, s = player.step(*args, play.Pending(play.State(early=True)))
    assert rotate(a, seat) == BOMB and s.considered
