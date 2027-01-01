"""Public prefixes for a missed rescue, a recapture and a misplaced rescue."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge119
from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models import rival
from junqi.search import rival_draws as sim
from junqi.search import rival_save as guard
from scripts import partition_check as ck
from scripts import rival_eval as trial
from scripts.rival_follow import captures

CASE = Path(__file__).with_name("rival147.json")
OLD = (47, 46)
SAVE = (45, 46)
BOMB = (38, 34)


def position(group="142", seat=0):
    row = json.loads(CASE.read_text())[group]
    assert set(row) == {"own", "first", "events"} and len(row["own"]) == 30
    own = [0] * 30 + row["own"]
    h = row["events"]
    return (
        own[::-1] if seat else own,
        seat,
        row["first"] ^ seat,
        list(map(reverse, h)) if seat else h,
    )


class Prior:
    def distribution(self, *_):
        return torch.full((25, 12), 1 / 12)


@pytest.mark.parametrize("mode", rival.MODES)
def test_joint_distribution_cannot_assign_impossible_ranks(mode):
    v = reconstruct(*position())
    assert v == reconstruct(*position(seat=1))
    model = rival.Rival(mode)
    b, a, p = guard.distribution(SimpleNamespace(search=Prior()), model, v, OLD)
    assert p.shape == (len(a), 10) and float(p.sum()) == pytest.approx(1)
    _, s = next(ck.advance(ck.position(v), OLD))
    allowed = dict(ck.replies(s))
    assert set(a) == set(allowed)
    for k, m in enumerate(a):
        assert {i + 1 for i, w in enumerate(p[k]) if w} == allowed[m]
    assert p[a.index((14, 27)), 1:].sum() == 0
    b[40] = -9
    with pytest.raises(ValueError, match="unmasked"):
        rival.encode(Prior(), b, v.history, v.quiet)


def test_context_is_invariant_to_order_and_independent_of_other_positions():
    net = rival.Rival("context")
    x = torch.ones(5, rival.WIDTH)
    x[1:] = torch.arange(1, 5)[:, None]
    ends = torch.tensor([[0, 5], [0, 1], [6, 5], [0, 1], [6, 5]])
    baseline = net(x[:3], ends[:3], torch.tensor([0, 0, 0]), 1)
    ids = torch.tensor([2, 4, 0, 3, 1])
    grouped = net(x[ids], ends[ids], (ids >= 3).long(), 2)
    for a, b in zip(baseline, grouped, strict=True):
        torch.testing.assert_close(a, b[[2, 4, 0]])


def test_trade_not_counted_as_losing_to_a_stronger_piece(monkeypatch):
    p = torch.zeros(2, 10)
    p[0, 6:10] = torch.tensor([0.5, 0.1, 0.1, 0.1])
    p[1, 9] = 0.2
    monkeypatch.setattr(guard, "distribution", lambda *_: ([7, 9], [(3, 0), (3, 1)], p))
    assert guard.risks(None, None, None, None) == pytest.approx({0: 0.3, 1: 0.2})


def test_recapture_depends_on_which_attacker_moves():
    v = reconstruct(*position("145"))
    assert v.board[38] == 10
    outcomes = captures(v, BOMB)
    assert outcomes[29, 14, 1] and not outcomes[9, 14, 1]
    assert captures(reconstruct(*position()), OLD) == {(40, 45, 1): False}


def test_preventive_move_requires_risk_and_defence(monkeypatch):
    v = reconstruct(*position())
    assert guard.candidate(v.board, 0, OLD)
    assert not guard.candidate(v.board, 65, OLD)
    assert guard.protected(v, ck.position(v).known, SAVE)
    risk = {OLD: 0.39, SAVE: 0.0}
    monkeypatch.setattr(guard, "risks", lambda _a, _b, _c, m: {45: risk.get(m, 0.99)})
    monkeypatch.setattr(
        guard.play.p, "neural_prior", lambda a, v: [int(m == SAVE) for m in v.actions]
    )
    assert guard.propose(None, None, v, OLD) is None
    risk[OLD] = 0.41
    assert guard.propose(None, None, v, OLD) == guard.Save(SAVE, 45, 0.41, 0.0, 3)
    risk[SAVE] = 0.081
    assert guard.propose(None, None, v, OLD) is None
    risk[SAVE] = 0.0
    monkeypatch.setattr(guard.play, "horizon", lambda *_: 1)
    assert guard.propose(None, None, v, OLD) is None


@pytest.mark.parametrize("seat", [0, 1])
def test_player_preserves_commitments_and_never_tries_twice(monkeypatch, seat):
    play = guard.play

    class Base:
        actor = None
        post = play.State()

        def step(self, *args):
            return rotate(OLD, seat), self.post

    base = Base()
    p = guard.Player(base, None)
    monkeypatch.setattr(
        guard, "propose", lambda *_: guard.Save(SAVE, 45, 0.41, 0.01, 3)
    )
    args = position(seat=seat)
    a, s = p.step(*args)
    assert rotate(a, seat) == SAVE and s.considered
    for state in (s, play.Pending(play.State(warned=True))):
        a, end = p.step(*args, state)
        assert rotate(a, seat) == OLD and end.considered
    a, end = guard.Player(base, None, same=True).step(*args)
    assert rotate(a, seat) == OLD and end.considered
    base.post = play.State(warned=True)
    a, end = p.step(*args)
    assert rotate(a, seat) == OLD and end == play.Pending(base.post, True)


@pytest.mark.skipif(
    not all((CASE.parents[1] / p).is_file() for p in challenge119.FILES),
    reason="frozen 140 checkpoints",
)
def test_matched_draws_repeat_on_opposite_seat_and_reversed_action_order():
    trial.ev.web.setup()
    actor = trial.ev.web.player.actor
    v = reconstruct(*position())
    u = reconstruct(*position(seat=1))
    a = list(sim.responses(actor, v, [OLD, SAVE], 2, verify=True))
    b = list(sim.responses(actor, u, [SAVE, OLD], 2, verify=True))
    assert a == [row[::-1] for row in b] and len(a) == 2
    with pytest.raises(ValueError, match="quiet"):
        list(sim.responses(actor, v, [(1, 1)], 1))


@pytest.mark.parametrize("seat", [0, 1])
def test_rescuing_i5_must_not_abandon_f4(monkeypatch, seat):
    args = position("108", seat)
    v = reconstruct(*args)
    old, new = (28, 23), (44, 38)
    assert v.board[28] == v.board[44] == 7
    assert guard.threats(v, new) - guard.threats(v, old) == {(29, 28, 8), (29, 28, 9)}
    assert guard.protected(v, ck.position(v).known, new)

    class Base:
        actor = None

        def step(self, *args):
            return rotate(old, seat), guard.play.State()

    monkeypatch.setattr(
        guard, "propose", lambda *_: guard.Save(new, 44, 0.77, 0.007, 3)
    )
    for preserve, action in ((False, new), (True, old)):
        a, s = guard.Player(Base(), None, preserve=preserve).step(*args)
        assert rotate(a, seat) == action and s.considered


def test_threat_subset_preserves_a_real_rescue():
    v = reconstruct(*position())
    assert guard.threats(v, SAVE) < guard.threats(v, OLD)
